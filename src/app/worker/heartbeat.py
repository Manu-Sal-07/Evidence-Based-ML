"""Keeping a lease alive while a job runs.

The one place in this codebase where a thread is the right answer, and the
reason is worth being precise about, because "just use a thread" is exactly
the instinct the concurrency decision for week 8 rejected everywhere else.

The worker runs **one job at a time per process** — the work is CPU-bound, so
threads buy no parallelism under the GIL and only add K leases to manage and K
jobs to drain on shutdown. The heartbeat is the exception because it is not
work: it sleeps, wakes, issues one tiny UPDATE, and sleeps again. It holds the
GIL for microseconds per interval.

The GIL caveat, stated honestly rather than waved away: this thread only runs
when the interpreter hands it a turn. Pure-Python CPU loops release the GIL
every few milliseconds (`sys.setswitchinterval`), so it gets its turn. A long
call *inside* a C extension that does not release the GIL would starve it —
and that is a real possibility in a pandas or sklearn call. The lease is
therefore sized generously relative to the heartbeat interval (default: a
90-second lease refreshed every 30), so the thread would have to miss three
consecutive turns before anything is lost. **Not measured under real training
load** — week 9 puts that work in a container where the heartbeat lives in the
supervising process and is not subject to it at all.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.domain.jobs import LeaseState
from app.infrastructure.db.repositories import SqlAlchemyJobRepository
from app.infrastructure.logging import get_logger

_log = get_logger("app.worker.heartbeat")


class Heartbeat:
    """Extends one job's lease until told to stop, and reports what it sees.

    Owns **its own SQLAlchemy session, on its own connection**, and that is
    not an optimisation — it is a correctness requirement, twice over.

    First, a `Session` is not thread-safe. Sharing one with the handler would
    interleave two threads' statements on one connection, which fails in ways
    that are hard to read and harder to reproduce.

    Second, and worse: this thread must **commit** to make the extended lease
    visible to the reaper and to other workers. If it shared the handler's
    connection, its commit would commit the handler's half-finished
    transaction along with it — silently, in the middle of the handler's work.
    """

    def __init__(
        self,
        *,
        engine: Engine,
        job_id: UUID,
        worker_id: str,
        lease_seconds: int,
        interval_seconds: float,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._engine = engine
        self._job_id = job_id
        self._worker_id = worker_id
        self._lease_seconds = lease_seconds
        self._interval = interval_seconds
        self._now = clock or (lambda: datetime.now(UTC))

        self._stop = threading.Event()
        self._cancelled = threading.Event()
        self._lease_lost = threading.Event()
        self._thread: threading.Thread | None = None

    # --- what the handler reads ---------------------------------------------

    @property
    def cancellation_requested(self) -> bool:
        return self._cancelled.is_set()

    @property
    def lease_lost(self) -> bool:
        return self._lease_lost.is_set()

    # --- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        # A daemon thread: if the main thread dies hard, this one must not keep
        # the process alive extending a lease for work nobody is doing.
        self._thread = threading.Thread(
            target=self._run, name=f"heartbeat-{self._job_id}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            # Bounded, so a wedged heartbeat cannot block shutdown forever.
            self._thread.join(timeout=self._interval + 5.0)
            self._thread = None

    def _run(self) -> None:
        # `Event.wait` rather than `sleep`, so `stop()` is observed
        # immediately instead of after up to a full interval. On a 30-second
        # interval that is the difference between a 0.1-second shutdown and a
        # 30-second one, on every job, forever.
        while not self._stop.wait(self._interval):
            try:
                state = self._beat()
            except Exception:  # pragma: no cover - a transient DB blip
                # A failed heartbeat is not fatal: the lease has not expired
                # yet, and the next beat may well succeed. Logged, not raised
                # — an exception here would die silently inside a thread.
                _log.warning("heartbeat.failed", job_id=str(self._job_id), exc_info=True)
                continue

            if state is LeaseState.CANCEL_REQUESTED:
                self._cancelled.set()
            elif state is LeaseState.LOST:
                # The reaper decided this worker was dead and somebody else
                # has the job. Stop beating: continuing would be this worker
                # trying to steal back a lease it no longer holds.
                _log.warning("heartbeat.lease_lost", job_id=str(self._job_id))
                self._lease_lost.set()
                return

    def _beat(self) -> LeaseState:
        with Session(self._engine, expire_on_commit=False) as session:
            jobs = SqlAlchemyJobRepository(session)
            state = jobs.heartbeat(
                self._job_id,
                worker_id=self._worker_id,
                lease_seconds=self._lease_seconds,
                now=self._now(),
            )
            session.commit()
        return state


@contextmanager
def heartbeating(
    *,
    engine: Engine,
    job_id: UUID,
    worker_id: str,
    lease_seconds: int,
    interval_seconds: float,
) -> Iterator[Heartbeat]:
    """Run a heartbeat for the duration of a block, and always stop it.

    A context manager because the failure mode of forgetting is invisible: a
    leaked heartbeat thread goes on extending the lease of a job nobody is
    running, so the reaper never recovers it and the work silently never
    happens.
    """
    beat = Heartbeat(
        engine=engine,
        job_id=job_id,
        worker_id=worker_id,
        lease_seconds=lease_seconds,
        interval_seconds=interval_seconds,
    )
    beat.start()
    try:
        yield beat
    finally:
        beat.stop()
