"""The queue's policy, tested without a queue.

Everything here is a pure function or a fake repository. That is the argument
for splitting `domain/jobs.py` and `application/jobs.py` away from
`worker/loop.py` in the first place: the decisions — retry or not, how long to
wait, which handler, what a lost lease means — are the part that can be wrong,
and none of them needs Postgres, a process, or a `sleep` to be wrong in front
of a test.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from app.application.jobs import JobContext, JobExecutor, JobReadService, JobRegistry
from app.domain.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    ServiceUnavailableError,
)
from app.domain.jobs import (
    JOB_TYPES,
    FailureAction,
    Job,
    JobCancelled,
    LeaseState,
    RetryPolicy,
    classify_failure,
    profile_dataset_job,
    resolve_failure,
    resume_investigation_job,
    run_investigation_job,
    should_retry,
)

NOW = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)


def _job(**overrides: object) -> Job:
    defaults: dict[str, object] = {
        "id": uuid4(),
        "type": "profile_dataset",
        "payload": {"dataset_version_id": str(uuid4())},
        "status": "RUNNING",
        "idempotency_key": f"profile:{uuid4()}",
        "created_at": NOW,
        "attempts": 1,
        "max_attempts": 3,
        "locked_by": "worker-1",
    }
    defaults.update(overrides)
    return Job(**defaults)  # type: ignore[arg-type]


# --- backoff ------------------------------------------------------------------


def test_backoff_without_jitter_doubles_from_the_base() -> None:
    policy = RetryPolicy(base_seconds=1.0, multiplier=2.0, jitter=False)
    # attempts is the count already made, so the first failure waits `base`.
    assert [policy.delay_for(n).total_seconds() for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 8.0]


def test_backoff_is_capped_so_a_long_lived_job_does_not_schedule_itself_into_next_month() -> None:
    policy = RetryPolicy(base_seconds=1.0, max_seconds=30.0, jitter=False)
    assert policy.delay_for(20).total_seconds() == 30.0


def test_jitter_spreads_retries_below_the_nominal_delay() -> None:
    """Full jitter: a uniform draw over [0, delay].

    The property that matters is not the exact number, it is that two jobs
    failing at the same instant do not retry at the same instant. A provider
    outage fails every in-flight job together, and a fixed schedule would have
    all of them re-hit the recovering dependency in lockstep, forever.
    """
    draws = iter([0.0, 0.5, 1.0])
    policy = RetryPolicy(base_seconds=8.0, jitter=True, rng=lambda: next(draws))
    assert [policy.delay_for(1).total_seconds() for _ in range(3)] == [0.0, 4.0, 8.0]


def test_next_run_after_is_a_timestamp_not_a_duration() -> None:
    """Backoff must survive the worker that scheduled it.

    Expressed as `run_after`, a retry is invisible to the claim query until
    its time comes — so it happens even if the worker that failed the job dies
    a millisecond later. A `sleep` in a worker would not.
    """
    policy = RetryPolicy(base_seconds=10.0, jitter=False)
    assert policy.next_run_after(attempts=1, now=NOW) == NOW + timedelta(seconds=10)


# --- classification -----------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ServiceUnavailableError("minio is down"), FailureAction.RETRY),
        (ConnectionResetError("peer hung up"), FailureAction.RETRY),
        (MemoryError(), FailureAction.RETRY),
        (RuntimeError("something nobody predicted"), FailureAction.RETRY),
        (NotFoundError("no such dataset version"), FailureAction.DEAD),
        (InvalidInputError("payload is missing an id"), FailureAction.DEAD),
        (ConflictError("already exists"), FailureAction.DEAD),
        (JobCancelled("stop"), FailureAction.CANCELLED),
    ],
)
def test_retry_infrastructure_never_retry_input(
    exc: BaseException, expected: FailureAction
) -> None:
    """The whole policy in one rule.

    A dataset version that does not exist will not exist in thirty seconds
    either, so retrying an `InvalidInputError` buys nothing but delay before
    the same answer. A connection reset is the opposite.
    """
    assert classify_failure(exc) is expected


def test_budget_is_checked_after_classification_not_before() -> None:
    """Order matters, and getting it backwards is a plausible mistake.

    A retry budget is permission to try again, not a reason to. A permanent
    failure on attempt 1 of 3 still goes DEAD immediately.
    """
    resolution = resolve_failure(
        InvalidInputError("bad payload"),
        attempts=1,
        max_attempts=3,
        policy=RetryPolicy(jitter=False),
        now=NOW,
    )
    assert resolution.action is FailureAction.DEAD
    assert resolution.retry_at is None


def test_a_retryable_failure_with_no_budget_left_goes_dead() -> None:
    resolution = resolve_failure(
        ServiceUnavailableError("still down"),
        attempts=3,
        max_attempts=3,
        policy=RetryPolicy(jitter=False),
        now=NOW,
    )
    assert resolution.action is FailureAction.DEAD
    assert resolution.retry_at is None


def test_a_retryable_failure_with_budget_gets_a_future_run_after() -> None:
    resolution = resolve_failure(
        ServiceUnavailableError("down"),
        attempts=1,
        max_attempts=3,
        policy=RetryPolicy(base_seconds=5.0, jitter=False),
        now=NOW,
    )
    assert resolution.action is FailureAction.RETRY
    assert resolution.retry_at == NOW + timedelta(seconds=5)


def test_attempts_counted_at_claim_is_what_stops_a_poison_job() -> None:
    """The counter-intuitive rule, asserted so it cannot quietly be changed.

    `attempts` is incremented when a job is *claimed*, so a worker that is
    OOM-killed still burns an attempt even though it never reached a failure
    handler. Counting at failure time instead would leave this at 0 forever
    for exactly the jobs that kill their workers — reaped, requeued, and fatal
    again, in a loop with no exit.
    """
    assert should_retry(attempts=2, max_attempts=3) is True
    assert should_retry(attempts=3, max_attempts=3) is False


# --- job construction ---------------------------------------------------------


def test_every_constructed_job_type_is_on_the_allow_list() -> None:
    ids = (uuid4(), uuid4())
    jobs = [
        profile_dataset_job(dataset_version_id=ids[0], now=NOW),
        run_investigation_job(investigation_id=ids[0], now=NOW),
        resume_investigation_job(investigation_id=ids[0], plan_version_id=ids[1], now=NOW),
    ]
    assert {job.type for job in jobs} <= JOB_TYPES


def test_idempotency_keys_are_derived_from_the_subject_not_random() -> None:
    """Two enqueues of the same work must collide, deterministically.

    A random key would make the unique index decorative: every retried HTTP
    request would produce a second job, and the "one outstanding job per key"
    invariant would be unenforceable.
    """
    version_id = uuid4()
    first = profile_dataset_job(dataset_version_id=version_id, now=NOW)
    second = profile_dataset_job(dataset_version_id=version_id, now=NOW + timedelta(hours=1))
    assert first.idempotency_key == second.idempotency_key == f"profile:{version_id}"
    assert first.id != second.id


def test_resume_is_keyed_on_the_plan_version_matching_the_execution() -> None:
    """Keyed on the version, not the investigation, and deliberately so.

    `executions.idempotency_key` is `execute:{plan_version_id}`: one approved
    version, one execution, one resume. Keying the job on the investigation
    would collide with week 11's revision legitimately resuming the same
    investigation a second time.
    """
    investigation_id, version_id = uuid4(), uuid4()
    job = resume_investigation_job(
        investigation_id=investigation_id, plan_version_id=version_id, now=NOW
    )
    assert job.idempotency_key == f"resume:{version_id}"
    # Lower number sorts first in the claim query: a human is waiting on the
    # approval they just gave, and nobody is watching an upload.
    assert job.priority < profile_dataset_job(dataset_version_id=uuid4(), now=NOW).priority


def test_a_payload_holds_only_json_round_trippable_ids() -> None:
    """The same constraint week 7 put on graph state, for the same reason.

    A job row may be claimed by another process on another machine after a
    redeploy. Anything that cannot survive a JSON round trip cannot survive
    the gap between enqueue and claim — and it would fail at exactly the
    moment nothing is watching.
    """
    import json

    job = resume_investigation_job(investigation_id=uuid4(), plan_version_id=uuid4(), now=NOW)
    assert json.loads(json.dumps(dict(job.payload))) == dict(job.payload)
    assert all(isinstance(value, str) for value in job.payload.values())


# --- the registry -------------------------------------------------------------


def test_an_unregistered_type_is_refused_rather_than_looked_up() -> None:
    """`jobs.type` comes out of a database row, so it is untrusted input.

    Resolving it through `importlib`, `eval` or `globals()` would turn one bad
    INSERT into arbitrary code execution in the process that holds the
    database credentials. Same rule `model_registry` follows for `model_key`.
    """
    registry = JobRegistry()
    with pytest.raises(InvalidInputError, match="no handler"):
        registry.resolve("profile_dataset")


def test_registering_a_type_that_is_not_on_the_allow_list_fails_at_wiring_time() -> None:
    registry = JobRegistry()
    with pytest.raises(InvalidInputError, match="not a known job type"):
        registry.register("os.system", lambda ctx: None)


def test_registering_the_same_type_twice_is_refused() -> None:
    """Silently replacing a handler would make wiring order load-bearing."""
    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: None)
    with pytest.raises(InvalidInputError, match="already registered"):
        registry.register("profile_dataset", lambda ctx: None)


def test_a_worker_only_claims_types_it_can_run() -> None:
    """Otherwise one misconfigured worker drains the queue into DEAD."""
    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: None)
    assert registry.types == ("profile_dataset",)


# --- the executor -------------------------------------------------------------


class FakeJobRepository:
    """Records what was written, so the executor's decisions are assertable."""

    def __init__(self) -> None:
        self.completed: list[tuple[UUID, str | None]] = []
        self.failed: list[tuple[UUID, str, datetime | None, str | None]] = []
        self.cancelled: list[UUID] = []
        #: Simulates a lease that was stolen: every terminal write refuses.
        self.owner_matches = True

    def complete(self, job_id: UUID, *, owner: str | None, now: datetime) -> bool:
        self.completed.append((job_id, owner))
        return self.owner_matches

    def fail(
        self,
        job_id: UUID,
        *,
        error: str,
        retry_at: datetime | None,
        owner: str | None,
        now: datetime,
    ) -> bool:
        self.failed.append((job_id, error, retry_at, owner))
        return self.owner_matches

    def mark_cancelled(self, job_id: UUID, *, owner: str | None, now: datetime) -> bool:
        self.cancelled.append(job_id)
        return self.owner_matches


class FakeUnitOfWork:
    def __init__(self) -> None:
        self.commits = 0

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:  # pragma: no cover - never reached here
        pass


def _executor(registry: JobRegistry, jobs: FakeJobRepository, uow: FakeUnitOfWork) -> JobExecutor:
    return JobExecutor(
        jobs=jobs,  # type: ignore[arg-type]
        uow=uow,  # type: ignore[arg-type]
        registry=registry,
        retry_policy=RetryPolicy(base_seconds=5.0, jitter=False),
        clock=lambda: NOW,
    )


def _noop_cancel() -> None:
    return None


def test_a_handler_that_returns_normally_completes_the_job() -> None:
    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: None)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    job = _job()
    outcome = _executor(registry, jobs, uow).run(job, check_cancelled=_noop_cancel)

    assert outcome.action == "COMPLETED"
    assert jobs.completed == [(job.id, "worker-1")]
    assert uow.commits == 1


def test_a_handler_that_recorded_a_domain_failure_still_completes() -> None:
    """The answer to "should the queue retry the planner?", as a test.

    The planner already retries once internally (week 6's
    reprompt-once-then-fail) and the graph parks the investigation in
    NEEDS_LLM. That is a result the user can see, not a queue failure. If the
    job retried too, three attempts times two prompts would be six LLM calls
    billed to reach a conclusion the first attempt already had.
    """
    recorded: list[str] = []

    def handler(ctx: JobContext) -> None:
        recorded.append("investigation parked in NEEDS_LLM")

    registry = JobRegistry()
    registry.register("run_investigation", handler)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    outcome = _executor(registry, jobs, uow).run(
        _job(type="run_investigation"), check_cancelled=_noop_cancel
    )

    assert outcome.action == "COMPLETED"
    assert recorded == ["investigation parked in NEEDS_LLM"]
    assert jobs.failed == []


def test_an_unexpected_exception_schedules_a_retry() -> None:
    def handler(ctx: JobContext) -> None:
        raise ConnectionResetError("peer hung up")

    registry = JobRegistry()
    registry.register("profile_dataset", handler)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    outcome = _executor(registry, jobs, uow).run(_job(attempts=1), check_cancelled=_noop_cancel)

    assert outcome.action == "QUEUED"
    assert jobs.failed[0][2] == NOW + timedelta(seconds=5)
    # The class name is in the message, because "peer hung up" alone does not
    # say what kind of failure it was to whoever reads the row later.
    assert "ConnectionResetError" in jobs.failed[0][1]


def test_a_domain_error_goes_dead_without_burning_the_budget() -> None:
    def handler(ctx: JobContext) -> None:
        raise NotFoundError("that dataset version does not exist")

    registry = JobRegistry()
    registry.register("profile_dataset", handler)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    outcome = _executor(registry, jobs, uow).run(_job(attempts=1), check_cancelled=_noop_cancel)

    assert outcome.action == "DEAD"
    assert jobs.failed[0][2] is None


def test_the_last_attempt_of_a_retryable_failure_goes_dead() -> None:
    def handler(ctx: JobContext) -> None:
        raise ServiceUnavailableError("minio still down")

    registry = JobRegistry()
    registry.register("profile_dataset", handler)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    outcome = _executor(registry, jobs, uow).run(
        _job(attempts=3, max_attempts=3), check_cancelled=_noop_cancel
    )

    assert outcome.action == "DEAD"


def test_a_cooperating_handler_is_recorded_as_cancelled_not_failed() -> None:
    """Cancellation is not a failure, so it must not consume a retry.

    A cancelled job that went through the failure path would be requeued and
    run again — the user would have asked for it to stop and watched it start
    over.
    """

    def handler(ctx: JobContext) -> None:
        ctx.check_cancelled()

    def cancelled() -> None:
        raise JobCancelled("the user asked for this to stop")

    registry = JobRegistry()
    registry.register("profile_dataset", handler)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    outcome = _executor(registry, jobs, uow).run(_job(), check_cancelled=cancelled)

    assert outcome.action == "CANCELLED"
    assert jobs.failed == []


def test_a_worker_that_lost_its_lease_writes_nothing_and_is_told_so() -> None:
    """The most subtle failure in the whole queue.

    A worker can lose its lease without noticing: pause it long enough — a
    stop-the-world GC, a hypervisor migration — and the reaper concludes it
    died, requeues the job, and a second worker claims it. If the first worker
    then wakes up and writes COMPLETED, it stamps a terminal status over a job
    another process is actively running, and the second worker's result lands
    on a row nobody believes is in flight.

    The ownership guard is what makes that write a no-op, and this asserts the
    executor notices rather than reporting success.
    """
    registry = JobRegistry()
    registry.register("profile_dataset", lambda ctx: None)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()
    jobs.owner_matches = False

    outcome = _executor(registry, jobs, uow).run(_job(), check_cancelled=_noop_cancel)

    assert outcome.action == "LEASE_LOST"


def test_an_interrupted_worker_requeues_its_job_immediately_and_re_raises() -> None:
    """Ctrl-C during a job should not cost a lease-duration of dead air.

    The reaper would recover this eventually, but "eventually" is 90 seconds
    on every deploy for whoever is waiting. Requeueing now and re-raising lets
    shutdown proceed while the job becomes claimable at once.
    """

    def handler(ctx: JobContext) -> None:
        raise KeyboardInterrupt

    registry = JobRegistry()
    registry.register("profile_dataset", handler)
    jobs, uow = FakeJobRepository(), FakeUnitOfWork()

    job = _job()
    with pytest.raises(KeyboardInterrupt):
        _executor(registry, jobs, uow).run(job, check_cancelled=_noop_cancel)

    assert jobs.failed[0][2] == NOW  # run_after = now, i.e. claimable at once


def test_lease_states_are_distinct_so_a_caller_cannot_confuse_them() -> None:
    """`LOST` and `CANCEL_REQUESTED` must never collapse into "not extended".

    They demand opposite responses: a cancellation means stop and record
    CANCELLED; a lost lease means stop and record *nothing*, because somebody
    else owns the row.
    """
    assert len({LeaseState.EXTENDED, LeaseState.CANCEL_REQUESTED, LeaseState.LOST}) == 3


def test_registry_types_are_passed_to_claim_as_a_sequence() -> None:
    registry = JobRegistry()
    for job_type in sorted(JOB_TYPES):
        registry.register(job_type, lambda ctx: None)
    types: Sequence[str] = registry.types
    assert set(types) == JOB_TYPES


class _EmptyReadRepos:
    """Every lookup returns `None` — enough to prove `_owned_by` resolves a
    *chain*, without needing real rows. What this actually checks is that no
    real job type falls through to the "no ownership resolver" branch."""

    def get_version(self, _id: UUID):  # noqa: ANN001, ANN202
        return None

    def get(self, _id: UUID):  # noqa: ANN001, ANN202
        return None

    def get_plan(self, _id: UUID):  # noqa: ANN001, ANN202
        return None


def test_every_job_type_resolves_an_owner() -> None:
    """`01 roadmap.md` 15.4. `JobReadService._owned_by` dispatches on
    `job.type`; a job type added to `JOB_TYPES` without a matching branch
    there is not a crash — it is a `GET /jobs/{id}` on someone else's job
    that raises `NotFoundError` for the *right* reason today only by luck.
    This is the test that turns tomorrow's wrong reason into a failing test
    instead of a silent IDOR.
    """
    repos = _EmptyReadRepos()
    service = JobReadService(
        jobs=repos,  # type: ignore[arg-type]
        datasets=repos,  # type: ignore[arg-type]
        investigations=repos,  # type: ignore[arg-type]
        plans=repos,  # type: ignore[arg-type]
        projects=repos,  # type: ignore[arg-type]
    )
    payloads = {
        "profile_dataset": {"dataset_version_id": str(uuid4())},
        "detect_leakage": {"investigation_id": str(uuid4())},
        "run_investigation": {"investigation_id": str(uuid4())},
        "resume_investigation": {"investigation_id": str(uuid4())},
        "revise_plan": {"plan_version_id": str(uuid4())},
    }
    assert set(payloads) == JOB_TYPES, "a job type was added without a payload case here too"

    from app.domain.entities import User

    user = User(id=uuid4(), email="x@example.com", password_hash="h", role="user", is_active=True)
    for job_type, payload in payloads.items():
        job = _job(type=job_type, payload=payload)
        # Every lookup misses, so this must resolve to "not owned" — never
        # raise. Raising here means this job type has no case in `_owned_by`.
        assert service._owned_by(job, user) is False  # noqa: SLF001
