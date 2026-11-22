"""The claim loop.

Deliberately boring, and that is the design. Everything with a decision in it
— what a failure means, whether to retry, how long to wait, which handler runs
— lives in `domain/jobs.py` and `application/jobs.py`, where it can be tested
without a process. What is left here is the part that genuinely needs a
process: claim, run, record, repeat, and stop politely when asked.

Concurrency model (decided this week): **one job at a time per process.**
Scale by running more worker processes. The work is CPU-bound — pandas
profiling now, sklearn training from week 9 — so threads buy no parallelism
under the GIL, while costing K leases to heartbeat, K jobs to drain on
shutdown, and a blast radius of K jobs per crash. The stated cost is that a
process sits idle during the I/O parts (S3 download, LLM call) and that N
concurrent jobs need N processes, each holding its own connections against the
cluster-wide `max_connections` ceiling week 1 warned about.
"""

from __future__ import annotations

import os
import signal
import socket
import threading
import time
import types
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.application.jobs import JobExecutor, JobRegistry
from app.domain.jobs import Job, JobCancelled, RetryPolicy
from app.infrastructure.db.repositories import SqlAlchemyJobRepository, SqlAlchemyUnitOfWork
from app.infrastructure.logging import correlation_scope, get_logger
from app.infrastructure.metrics import JOB_DURATION_SECONDS, JOBS_CLAIMED_TOTAL
from app.worker.heartbeat import heartbeating

_log = get_logger("app.worker.loop")


def default_worker_id() -> str:
    """Host, pid and a random suffix.

    Every part earns its place. The host and pid are what makes `SELECT
    locked_by FROM jobs WHERE status='RUNNING'` actually useful during an
    incident — you can go and look at that process. The random suffix is
    because pids are reused, and two workers on one host would otherwise be
    indistinguishable after a restart, which is exactly the moment the
    ownership guard on `complete()` needs them to differ.
    """
    return f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex[:8]}"


class Worker:
    """Claim, run, record, repeat."""

    def __init__(
        self,
        *,
        engine: Engine,
        registry: JobRegistry,
        worker_id: str | None = None,
        lease_seconds: int = 90,
        heartbeat_interval_seconds: float = 30.0,
        poll_interval_seconds: float = 1.0,
        reap_interval_seconds: float = 30.0,
        retry_policy: RetryPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._engine = engine
        self._registry = registry
        self._worker_id = worker_id or default_worker_id()
        self._lease_seconds = lease_seconds
        self._heartbeat_interval = heartbeat_interval_seconds
        self._poll_interval = poll_interval_seconds
        self._reap_interval = reap_interval_seconds
        self._retry_policy = retry_policy or RetryPolicy()
        self._now = clock or (lambda: datetime.now(UTC))

        self._stopping = threading.Event()
        self._last_reap: datetime | None = None

    @property
    def worker_id(self) -> str:
        return self._worker_id

    # --- lifecycle ------------------------------------------------------------

    def request_stop(self) -> None:
        """Stop after the current job. Safe to call from a signal handler."""
        self._stopping.set()

    def install_signal_handlers(self) -> None:
        """SIGTERM and SIGINT mean *finish what you are doing, then stop*.

        This is the graceful-shutdown contract a container runtime expects:
        SIGTERM, then a grace period, then SIGKILL. Setting an event rather
        than exiting is what makes the difference — a worker that exited here
        would abandon a job mid-write and leave it for the reaper, turning
        every routine deploy into a lease-expiry delay for whoever was
        waiting.

        A second signal is not special-cased. If an operator needs it gone
        now, SIGKILL is the honest way to say so, and the lease plus the
        reaper is exactly the mechanism that makes SIGKILL survivable.

        Platform note: on Windows, SIGTERM exists but is not delivered the way
        POSIX delivers it; SIGINT (Ctrl-C) is. Registered anyway so the same
        code path runs on the Linux container that actually ships.
        """

        def _handle(signum: int, _frame: types.FrameType | None) -> None:
            _log.info("worker.signal", signal=signal.Signals(signum).name)
            self.request_stop()

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)

    def run_forever(self) -> None:
        _log.info(
            "worker.start",
            worker_id=self._worker_id,
            job_types=list(self._registry.types),
            lease_seconds=self._lease_seconds,
        )
        while not self._stopping.is_set():
            self._maybe_reap()
            job = self._claim()
            if job is None:
                # Nothing to do. ADR-004 accepts ~1s of polling latency for
                # jobs measured in minutes; `LISTEN/NOTIFY` is the upgrade if
                # that ever stops being true. `Event.wait` rather than `sleep`
                # so a signal during the idle period is acted on at once.
                self._stopping.wait(self._poll_interval)
                continue
            self.run_one(job)
        _log.info("worker.stopped", worker_id=self._worker_id)

    def run_once(self) -> Job | None:
        """Claim and run a single job, if one is available.

        The entry point tests use. Everything `run_forever` adds is polling
        and signals, neither of which a test should have to wait for.
        """
        self._maybe_reap()
        job = self._claim()
        if job is not None:
            self.run_one(job)
        return job

    def drain(self, *, limit: int = 100) -> int:
        """Run every job that is currently runnable. Returns how many ran."""
        ran = 0
        while ran < limit:
            job = self._claim()
            if job is None:
                return ran
            self.run_one(job)
            ran += 1
        return ran

    # --- one job --------------------------------------------------------------

    def run_one(self, job: Job) -> None:
        """Run a claimed job under a live lease.

        The job id doubles as the correlation id, so every log line the
        handler emits — including the graph's, several layers down — can be
        joined back to the row. The same property week 1 gave requests, for
        the same reason: a failure you cannot trace back to its trigger is a
        failure you debug by guessing.
        """
        with correlation_scope(str(job.id)):
            _log.info(
                "job.claimed",
                job_id=str(job.id),
                job_type=job.type,
                attempt=job.attempts,
                max_attempts=job.max_attempts,
            )
            JOBS_CLAIMED_TOTAL.labels(job_type=job.type).inc()
            started = time.perf_counter()
            with heartbeating(
                engine=self._engine,
                job_id=job.id,
                worker_id=self._worker_id,
                lease_seconds=self._lease_seconds,
                interval_seconds=self._heartbeat_interval,
            ) as beat:

                def check_cancelled() -> None:
                    """What a handler calls at each point where stopping is safe.

                    Reads an in-memory flag the heartbeat set, not the
                    database. The heartbeat is already asking the row about
                    this on a timer, and a handler polling the database
                    directly would add a round trip to every checkpoint of
                    every job to learn something already known.
                    """
                    if beat.cancellation_requested:
                        raise JobCancelled(f"job {job.id} was cancelled")

                outcome = self._executor().run(job, check_cancelled=check_cancelled)

            JOB_DURATION_SECONDS.labels(job_type=job.type, outcome=outcome.action).observe(
                time.perf_counter() - started
            )
            log = _log.warning if outcome.action in {"DEAD", "LEASE_LOST"} else _log.info
            log(
                "job.finished",
                job_id=str(job.id),
                job_type=job.type,
                outcome=outcome.action,
                error=outcome.error,
                retry_at=outcome.retry_at.isoformat() if outcome.retry_at else None,
            )

    # --- internals ------------------------------------------------------------

    def _claim(self) -> Job | None:
        """Claim in its own committed transaction.

        Committing immediately is the whole point and is easy to get wrong. If
        the claim stayed open for the duration of the job, the row lock would
        be held the entire time — other workers would be protected by `SKIP
        LOCKED`, but **the lease would be invisible**: `lease_expires_at` is
        not readable by anyone until the transaction commits, so the reaper
        could not see it and a long job would look exactly like a dead one.
        Commit, then work.
        """
        with Session(self._engine, expire_on_commit=False) as session:
            jobs = SqlAlchemyJobRepository(session)
            job = jobs.claim(
                worker_id=self._worker_id,
                lease_seconds=self._lease_seconds,
                types=self._registry.types,
                now=self._now(),
            )
            session.commit()
        return job

    def _executor(self) -> JobExecutor:
        # A fresh session per job rather than one held across the loop: a
        # long-lived session accumulates identity-map state and, worse, holds
        # a connection from the pool for the entire lifetime of the worker
        # whether or not it is being used.
        session = Session(self._engine, expire_on_commit=False)
        return JobExecutor(
            jobs=SqlAlchemyJobRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
            registry=self._registry,
            retry_policy=self._retry_policy,
            clock=self._now,
        )

    def _maybe_reap(self) -> None:
        """Recover abandoned jobs, occasionally.

        Every worker reaps rather than one elected leader doing it. Leader
        election for a periodic idempotent UPDATE would be a distributed
        systems problem invented to avoid a cheap query: two workers reaping
        at once is not a race, because the second one's `WHERE
        lease_expires_at < now()` simply matches nothing.
        """
        now = self._now()
        if (
            self._last_reap is not None
            and (now - self._last_reap).total_seconds() < self._reap_interval
        ):
            return
        self._last_reap = now
        with Session(self._engine, expire_on_commit=False) as session:
            reaped = SqlAlchemyJobRepository(session).reap_expired_leases(now=now)
            session.commit()
        if reaped:
            _log.warning("worker.reaped", count=reaped, worker_id=self._worker_id)
