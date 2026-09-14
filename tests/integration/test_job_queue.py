"""The queue against a real Postgres.

The unit tests cover the policy. These cover the things only the database can
answer: whether `SKIP LOCKED` actually stops two workers taking one job,
whether a partial unique index really permits a second enqueue after the first
finishes, whether the reaper recovers a job whose worker was killed, and
whether the outbox property holds when the surrounding transaction rolls back.

Every one of these is a test that would pass against a mock and prove nothing.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.domain.errors import ServiceUnavailableError
from app.domain.jobs import (
    Job,
    JobCancelled,
    LeaseState,
    profile_dataset_job,
    resume_investigation_job,
)
from app.infrastructure.db.repositories import SqlAlchemyJobRepository, SqlAlchemyUnitOfWork

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("clean_tables")]

ALL_TYPES = ("profile_dataset", "run_investigation", "resume_investigation")


def _now() -> datetime:
    return datetime.now(UTC)


@pytest.fixture
def engine(migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    eng = create_engine(migrated_postgres_url)
    yield eng
    eng.dispose()


def _enqueue(engine, job: Job) -> Job:  # type: ignore[no-untyped-def]
    with Session(engine, expire_on_commit=False) as session:
        stored = SqlAlchemyJobRepository(session).enqueue(job)
        session.commit()
    return stored


def _claim(  # type: ignore[no-untyped-def]
    engine, worker_id: str, *, lease_seconds: int = 90, now: datetime | None = None
) -> Job | None:
    """Claim as `worker_id`.

    `now` is injectable because several tests below have to reason about a
    lease that expired, and the honest way to test that is to move the clock
    rather than to `sleep` past a real one. The reaper sets `run_after` to the
    time it ran, so a claim in those tests must use the same shifted clock or
    it is asking a different question.
    """
    with Session(engine, expire_on_commit=False) as session:
        job = SqlAlchemyJobRepository(session).claim(
            worker_id=worker_id, lease_seconds=lease_seconds, types=ALL_TYPES, now=now or _now()
        )
        session.commit()
    return job


def _read(engine, job_id) -> Job:  # type: ignore[no-untyped-def]
    with Session(engine, expire_on_commit=False) as session:
        job = SqlAlchemyJobRepository(session).get(job_id)
    assert job is not None
    return job


# --- enqueue ------------------------------------------------------------------


def test_enqueueing_the_same_key_twice_returns_the_first_job_rather_than_creating_a_second(
    engine,
) -> None:
    version_id = uuid4()
    first = _enqueue(engine, profile_dataset_job(dataset_version_id=version_id, now=_now()))
    second = _enqueue(engine, profile_dataset_job(dataset_version_id=version_id, now=_now()))

    assert first.id == second.id
    with Session(engine) as session:
        count = session.execute(
            text("SELECT count(*) FROM jobs WHERE idempotency_key = :k"),
            {"k": f"profile:{version_id}"},
        ).scalar_one()
    assert count == 1


def test_a_duplicate_enqueue_does_not_abort_the_surrounding_transaction(engine) -> None:
    """The reason `enqueue` is `ON CONFLICT DO NOTHING` and not a caught error.

    In Postgres, a constraint violation aborts the **entire** transaction:
    every later statement fails with "current transaction is aborted", and no
    `except IntegrityError` can rescue it without a SAVEPOINT. Since enqueue is
    the third write of the approval transaction, letting it raise would make a
    duplicate approval unrecoverable rather than merely redundant.

    This proves the transaction survives and its other writes still commit.
    """
    version_id = uuid4()
    _enqueue(engine, profile_dataset_job(dataset_version_id=version_id, now=_now()))

    with Session(engine, expire_on_commit=False) as session:
        jobs = SqlAlchemyJobRepository(session)
        jobs.enqueue(profile_dataset_job(dataset_version_id=version_id, now=_now()))
        # The statement that would fail if the transaction had been poisoned.
        other = jobs.enqueue(
            resume_investigation_job(investigation_id=uuid4(), plan_version_id=uuid4(), now=_now())
        )
        SqlAlchemyUnitOfWork(session).commit()

    assert _read(engine, other.id).status == "QUEUED"


def test_a_key_becomes_reusable_once_the_previous_job_has_finished(engine) -> None:
    """Why the unique index is partial, and `data-model.md` §3.7 is not.

    A plain unique index makes a key single-use forever, so re-profiling a
    dataset version after a profiler upgrade would be permanently blocked by a
    COMPLETED row from last month. The invariant actually wanted is "one
    *outstanding* job per key".
    """
    version_id = uuid4()
    first = _enqueue(engine, profile_dataset_job(dataset_version_id=version_id, now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None
    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).complete(claimed.id, owner="worker-1", now=_now())
        session.commit()

    second = _enqueue(engine, profile_dataset_job(dataset_version_id=version_id, now=_now()))
    assert second.id != first.id


# --- claiming -----------------------------------------------------------------


def test_claiming_increments_attempts_and_takes_a_lease(engine) -> None:
    job = _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")

    assert claimed is not None
    assert claimed.id == job.id
    # Incremented at claim, not at failure: a worker that is OOM-killed never
    # reaches a failure handler, so counting there would let a poison job loop
    # forever.
    assert claimed.attempts == 1
    assert claimed.locked_by == "worker-1"
    assert claimed.lease_expires_at is not None


def test_a_job_scheduled_for_the_future_is_invisible_to_a_claim(engine) -> None:
    """Backoff is a timestamp, not a sleep, and this is what makes it work."""
    job = profile_dataset_job(dataset_version_id=uuid4(), now=_now())
    _enqueue(engine, Job(**{**job.__dict__, "run_after": _now() + timedelta(hours=1)}))

    assert _claim(engine, "worker-1") is None


def test_a_worker_never_claims_a_type_it_cannot_run(engine) -> None:
    """Otherwise one misconfigured worker drains the queue into DEAD."""
    _enqueue(
        engine,
        resume_investigation_job(investigation_id=uuid4(), plan_version_id=uuid4(), now=_now()),
    )
    with Session(engine, expire_on_commit=False) as session:
        claimed = SqlAlchemyJobRepository(session).claim(
            worker_id="profiling-only", lease_seconds=90, types=("profile_dataset",), now=_now()
        )
        session.commit()
    assert claimed is None


def test_higher_priority_is_claimed_first(engine) -> None:
    """A human is waiting on the approval they just gave; nobody watches an upload."""
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    resume = _enqueue(
        engine,
        resume_investigation_job(investigation_id=uuid4(), plan_version_id=uuid4(), now=_now()),
    )

    first = _claim(engine, "worker-1")
    assert first is not None
    assert first.id == resume.id


def test_concurrent_workers_never_claim_the_same_job(engine) -> None:
    """`SKIP LOCKED`, proved with real threads on real connections.

    This is the one test in the file that cannot be faked. Eight workers race
    for five jobs on eight separate database connections. Without `SKIP
    LOCKED` they would serialise behind one row lock — each waiting for the
    row the first took, re-evaluating, finding it no longer QUEUED — and the
    queue's concurrency would be one. With it, a worker steps over locked rows
    and takes the next available one.

    The assertion is on *disjointness*, not on speed: the bug `SKIP LOCKED`
    prevents in the naive version (`SELECT` then `UPDATE`) is two workers
    claiming one job, which is duplicated work rather than slow work.
    """
    expected = {
        _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now())).id
        for _ in range(5)
    }

    claimed: list[Job] = []
    lock = threading.Lock()
    start = threading.Barrier(8)

    def worker(n: int) -> None:
        # A barrier rather than a stagger, so all eight hit the query in the
        # same instant. Claims spread out in time would not exercise the race.
        start.wait(timeout=10)
        job = _claim(engine, f"worker-{n}")
        if job is not None:
            with lock:
                claimed.append(job)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert len(claimed) == 5, "five jobs, five claims — no worker went empty-handed"
    assert {job.id for job in claimed} == expected
    assert len({job.locked_by for job in claimed}) == 5, "each job went to a different worker"


# --- leases, heartbeats and the reaper ----------------------------------------


def test_a_heartbeat_extends_the_lease(engine) -> None:
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1", lease_seconds=30)
    assert claimed is not None and claimed.lease_expires_at is not None

    with Session(engine, expire_on_commit=False) as session:
        state = SqlAlchemyJobRepository(session).heartbeat(
            claimed.id, worker_id="worker-1", lease_seconds=300, now=_now()
        )
        session.commit()

    assert state is LeaseState.EXTENDED
    after = _read(engine, claimed.id)
    assert after.lease_expires_at is not None
    assert after.lease_expires_at > claimed.lease_expires_at


def test_a_heartbeat_from_a_worker_that_no_longer_owns_the_job_reports_lost(engine) -> None:
    """`AND locked_by = :worker_id` is the clause under test.

    Without it a worker whose lease was stolen would happily extend a lease
    belonging to somebody else, and two processes would run one job to
    completion while each believed it held the row.
    """
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None

    with Session(engine, expire_on_commit=False) as session:
        state = SqlAlchemyJobRepository(session).heartbeat(
            claimed.id, worker_id="worker-2-imposter", lease_seconds=90, now=_now()
        )
        session.commit()

    assert state is LeaseState.LOST


def test_the_reaper_requeues_a_job_whose_worker_stopped_heartbeating(engine) -> None:
    """The only thing standing between `kill -9` and work that never happens.

    A held row lock could not do this: it dies with its connection and is
    invisible from outside, so nothing could tell a busy worker from a dead
    one. `lease_expires_at < now()` is a fact any process can read — which is
    exactly why the lease is a column and not a lock.
    """
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "doomed-worker", lease_seconds=90)
    assert claimed is not None

    # The worker is now, as far as anyone can tell, gone. The clock is moved
    # rather than slept through: a test that waited out a real 90-second lease
    # would be 90 seconds slower and no more convincing.
    later = _now() + timedelta(seconds=200)
    with Session(engine, expire_on_commit=False) as session:
        reaped = SqlAlchemyJobRepository(session).reap_expired_leases(now=later)
        session.commit()

    assert reaped == 1
    recovered = _read(engine, claimed.id)
    assert recovered.status == "QUEUED"
    assert recovered.lease_expires_at is None
    assert recovered.last_error is not None and "presumed dead" in recovered.last_error
    # And it is genuinely claimable again, by anybody — which is the part that
    # matters. A row set back to QUEUED that no claim can take would look
    # recovered and be just as lost.
    assert _claim(engine, "worker-2", now=later) is not None


def test_the_reaper_kills_a_job_that_has_already_spent_its_attempts(engine) -> None:
    """Otherwise a job that reliably kills its worker is reaped forever.

    The loop is: claim, crash the worker, lease expires, requeue, claim,
    crash... with `attempts` climbing past `max_attempts` and nothing ever
    looking at it. The branch under test is what makes the budget bind on the
    crash path as well as the exception path.
    """
    job = profile_dataset_job(dataset_version_id=uuid4(), now=_now())
    _enqueue(engine, Job(**{**job.__dict__, "max_attempts": 1}))
    claimed = _claim(engine, "doomed-worker")
    assert claimed is not None and claimed.attempts == 1

    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).reap_expired_leases(now=_now() + timedelta(seconds=200))
        session.commit()

    assert _read(engine, claimed.id).status == "DEAD"


def test_a_worker_that_lost_its_lease_cannot_write_over_the_new_owner(engine) -> None:
    """The ownership guard on every terminal write.

    Sequence: worker-1 claims, is paused past its lease, the reaper requeues,
    worker-2 claims — and then worker-1 wakes up and tries to finish. Its
    COMPLETED must be a no-op, because worker-2 is running the job right now
    and would find its own result written onto a row already marked terminal.
    """
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    first = _claim(engine, "worker-1")
    assert first is not None

    later = _now() + timedelta(seconds=200)
    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).reap_expired_leases(now=later)
        session.commit()
    second = _claim(engine, "worker-2", now=later)
    assert second is not None and second.id == first.id

    with Session(engine, expire_on_commit=False) as session:
        wrote = SqlAlchemyJobRepository(session).complete(first.id, owner="worker-1", now=_now())
        session.commit()

    assert wrote is False
    still_running = _read(engine, first.id)
    assert still_running.status == "RUNNING"
    assert still_running.locked_by == "worker-2"


# --- failure and retry --------------------------------------------------------


def test_a_failed_job_comes_back_queued_with_a_future_run_after(engine) -> None:
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None

    retry_at = _now() + timedelta(minutes=5)
    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).fail(
            claimed.id, error="boom", retry_at=retry_at, owner="worker-1", now=_now()
        )
        session.commit()

    failed = _read(engine, claimed.id)
    assert failed.status == "QUEUED"
    assert failed.last_error == "boom"
    # Not claimable yet — that is what the backoff *is*.
    assert _claim(engine, "worker-2") is None


def test_a_job_with_no_retry_budget_is_written_dead(engine) -> None:
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None

    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).fail(
            claimed.id, error="permanently broken", retry_at=None, owner="worker-1", now=_now()
        )
        session.commit()

    dead = _read(engine, claimed.id)
    assert dead.status == "DEAD"
    assert dead.lease_expires_at is None
    assert _claim(engine, "worker-2") is None


def test_the_error_column_is_truncated_so_a_retry_loop_cannot_fill_a_disk(engine) -> None:
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None

    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).fail(
            claimed.id, error="x" * 50_000, retry_at=None, owner="worker-1", now=_now()
        )
        session.commit()

    stored = _read(engine, claimed.id).last_error
    assert stored is not None and len(stored) == 2000


# --- cancellation -------------------------------------------------------------


def test_cancelling_a_queued_job_stops_it_before_it_starts(engine) -> None:
    """Nothing has begun, so there is nobody to cooperate with.

    Leaving it QUEUED and waiting for a worker to notice would mean the work
    the user withdrew gets started anyway, just so it can be stopped.
    """
    job = _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))

    with Session(engine, expire_on_commit=False) as session:
        changed = SqlAlchemyJobRepository(session).request_cancellation(job.id, now=_now())
        session.commit()

    assert changed is True
    assert _read(engine, job.id).status == "CANCELLED"
    assert _claim(engine, "worker-1") is None


def test_cancelling_a_running_job_asks_and_keeps_the_lease(engine) -> None:
    """CANCEL_REQUESTED keeps its lease deliberately.

    The job is still being worked on. Dropping the lease here would let the
    reaper requeue the very job we are trying to stop — and the replacement
    worker would start it over.
    """
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None

    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).request_cancellation(claimed.id, now=_now())
        session.commit()

    asked = _read(engine, claimed.id)
    assert asked.status == "CANCEL_REQUESTED"
    assert asked.lease_expires_at is not None

    # The worker learns about it on its next heartbeat, which is the one query
    # it already makes on a timer — no extra round trip to ask.
    with Session(engine, expire_on_commit=False) as session:
        state = SqlAlchemyJobRepository(session).heartbeat(
            claimed.id, worker_id="worker-1", lease_seconds=90, now=_now()
        )
        session.commit()
    assert state is LeaseState.CANCEL_REQUESTED


def test_cancelling_a_finished_job_changes_nothing(engine) -> None:
    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None
    with Session(engine, expire_on_commit=False) as session:
        SqlAlchemyJobRepository(session).complete(claimed.id, owner="worker-1", now=_now())
        session.commit()

    with Session(engine, expire_on_commit=False) as session:
        changed = SqlAlchemyJobRepository(session).request_cancellation(claimed.id, now=_now())
        session.commit()

    assert changed is False
    assert _read(engine, claimed.id).status == "COMPLETED"


# --- the database as the enforcer ---------------------------------------------


def test_a_job_type_nothing_can_handle_is_refused_by_the_database(engine) -> None:
    """The allow-list, enforced twice: in the registry and in a CHECK.

    A row whose type nothing handles would be claimed, refused, and retried
    until it died — measurable cost for a row that should never have existed.
    CLAUDE.md §6: prefer a constraint over an application check whenever a bad
    state can be made unrepresentable.
    """
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError, match="jobs_type_check"), engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO jobs (id, type, payload, idempotency_key) "
                "VALUES (:id, 'rm_-rf_slash', '{}'::jsonb, :key)"
            ),
            {"id": uuid4(), "key": f"evil:{uuid4()}"},
        )


def test_a_running_job_without_a_lease_is_unrepresentable(engine) -> None:
    """Both directions of the equivalence are real bugs.

    A RUNNING row with no expiry is a job no reaper can ever recover —
    invisible, permanent, and discoverable only by somebody noticing the work
    never happened. A QUEUED row with an expiry left behind is one the reaper
    keeps "recovering" forever.
    """
    from sqlalchemy.exc import IntegrityError

    with (
        pytest.raises(IntegrityError, match="jobs_lease_consistency_check"),
        engine.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO jobs (id, type, payload, status, idempotency_key, locked_by) "
                "VALUES (:id, 'profile_dataset', '{}'::jsonb, 'RUNNING', :key, 'w1')"
            ),
            {"id": uuid4(), "key": f"profile:{uuid4()}"},
        )


def test_the_claim_query_uses_the_partial_index_rather_than_scanning_history(engine) -> None:
    """Measured, not asserted (CLAUDE.md §4.5).

    `WHERE status = 'QUEUED'` keeps this index proportional to the *backlog*,
    not to the table. After a month of running, `jobs` is millions of
    COMPLETED rows and a handful of pending ones; a full index would grow with
    the history and make every claim slower over time.

    The plan is what proves it — a `Seq Scan` here would mean the partial
    index is not being used and the optimisation is imaginary.
    """
    for _ in range(50):
        _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))

    with engine.begin() as connection:
        connection.execute(text("ANALYZE jobs"))
        plan = "\n".join(
            row[0]
            for row in connection.execute(
                text(
                    "EXPLAIN SELECT id FROM jobs "
                    "WHERE status = 'QUEUED' AND run_after <= now() "
                    "ORDER BY priority, run_after LIMIT 1"
                )
            )
        )

    assert "jobs_claim_idx" in plan, plan


# --- end to end through the executor ------------------------------------------


def test_a_handler_that_cooperates_with_cancellation_is_recorded_as_cancelled(engine) -> None:
    from app.application.jobs import JobExecutor, JobRegistry

    _enqueue(engine, profile_dataset_job(dataset_version_id=uuid4(), now=_now()))
    claimed = _claim(engine, "worker-1")
    assert claimed is not None

    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: ctx.check_cancelled())

    def cancelled() -> None:
        raise JobCancelled("stop")

    with Session(engine, expire_on_commit=False) as session:
        outcome = JobExecutor(
            jobs=SqlAlchemyJobRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
            registry=registry,
        ).run(claimed, check_cancelled=cancelled)

    assert outcome.action == "CANCELLED"
    assert _read(engine, claimed.id).status == "CANCELLED"


def test_a_service_unavailable_failure_is_retried_and_eventually_dies(engine) -> None:
    """The full retry lifecycle against the real table.

    Three attempts, then DEAD — and the row still carries the last error, so
    `SELECT status, attempts, last_error FROM jobs WHERE status = 'DEAD'`
    answers "what broke and how many times did we try" without a log search.
    That inspectability is the secondary argument in ADR-004.
    """
    from app.application.jobs import JobExecutor, JobRegistry
    from app.domain.jobs import RetryPolicy

    registry = JobRegistry()

    def always_down(ctx: object) -> None:
        raise ServiceUnavailableError("minio is unreachable")

    registry.register("profile_dataset", always_down)

    job = profile_dataset_job(dataset_version_id=uuid4(), now=_now())
    _enqueue(engine, Job(**{**job.__dict__, "max_attempts": 3}))

    actions = []
    for _ in range(3):
        claimed = _claim(engine, "worker-1")
        assert claimed is not None, "the retry should have become claimable"
        with Session(engine, expire_on_commit=False) as session:
            outcome = JobExecutor(
                jobs=SqlAlchemyJobRepository(session),
                uow=SqlAlchemyUnitOfWork(session),
                registry=registry,
                # Zero backoff so the test asserts the *lifecycle* rather than
                # waiting out a real schedule. The schedule itself is a pure
                # function, unit-tested in `tests/unit/test_jobs.py`.
                retry_policy=RetryPolicy(base_seconds=0.0, jitter=False),
            ).run(claimed, check_cancelled=lambda: None)
        actions.append(outcome.action)

    assert actions == ["QUEUED", "QUEUED", "DEAD"]
    final = _read(engine, job.id)
    assert final.attempts == 3
    assert final.last_error is not None and "ServiceUnavailableError" in final.last_error
