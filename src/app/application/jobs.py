"""Running one job: the registry, the context, and the executor.

This is the consumer half of ADR-004. The producer half is three functions in
`domain/jobs.py` that the upload, investigation-creation and approval
transactions call as their own last write.

The split between this module and `app/worker/` is deliberate and is the same
split week 7 drew between `agents/runner.py` and the scripts that call it:
**the loop is not the interesting part.** What is interesting — resolving a
type string to a handler safely, deciding what a failure means, making sure a
cancelled job stops and a lost lease is not written over — is here, testable
without a process, a signal handler, or a `sleep`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from app.domain.entities import User
from app.domain.errors import InvalidInputError, NotFoundError
from app.domain.jobs import (
    JOB_TYPES,
    FailureAction,
    Job,
    JobCancelled,
    RetryPolicy,
    resolve_failure,
)
from app.domain.repositories import (
    DatasetRepository,
    InvestigationRepository,
    JobRepository,
    PlanRepository,
    ProjectRepository,
    UnitOfWork,
)


class CancellationCheck(Protocol):
    """Ask whether the user has asked for this job to stop.

    Passed into every handler rather than made available globally, so a
    handler cannot accidentally ignore it and cannot accidentally consult some
    other job's flag. Calling it raises `JobCancelled` when a cancellation has
    been requested, which means a handler cooperates by writing one line —
    `ctx.check_cancelled()` — at each point where stopping is safe.
    """

    def __call__(self) -> None: ...


@dataclass(frozen=True)
class JobContext:
    """Everything a handler is given.

    Note what is missing: no session, no repositories, no settings. Handlers
    are built by the composition root with their dependencies already bound
    (`worker/composition.py`), for the same reason the graph's nodes are —
    a handler that opened its own session would own a transaction boundary
    nobody else can see.
    """

    job: Job
    check_cancelled: CancellationCheck


#: A handler does its work and returns. Returning normally means COMPLETED,
#: *including* when it recorded a domain-level failure on the way (the planner
#: produced nothing valid; the graph parked the investigation in NEEDS_LLM).
#: That is a result the user can see and act on, not a queue failure, and
#: retrying it would only bill the same LLM calls again.
JobHandler = Callable[[JobContext], None]


class JobRegistry:
    """Type string -> handler. An allow-list, never a lookup by import.

    The same rule `domain/model_registry.py` follows for `model_key`, and for
    the same reason: `jobs.type` is a string that comes out of a database row.
    A row is not trusted input. Resolving it through `importlib`, `eval`, or
    even `globals()` would turn one bad INSERT into arbitrary code execution
    in the worker — the process that holds database credentials and, from
    week 9, the ability to start containers.

    Registration is also checked against `JOB_TYPES`, so a typo in a handler
    name fails at wiring time rather than by being silently unreachable.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, JobHandler] = {}

    def register(self, job_type: str, handler: JobHandler) -> None:
        if job_type not in JOB_TYPES:
            raise InvalidInputError(f"{job_type!r} is not a known job type")
        if job_type in self._handlers:
            raise InvalidInputError(f"a handler for {job_type!r} is already registered")
        self._handlers[job_type] = handler

    def resolve(self, job_type: str) -> JobHandler:
        handler = self._handlers.get(job_type)
        if handler is None:
            raise InvalidInputError(f"no handler is registered for job type {job_type!r}")
        return handler

    @property
    def types(self) -> tuple[str, ...]:
        """What this worker will claim.

        Passed to `claim()` so a worker never takes a job it cannot run. The
        alternative — claim anything, fail what you cannot handle — would let
        one misconfigured worker drain the queue into DEAD.
        """
        return tuple(sorted(self._handlers))


@dataclass(frozen=True)
class JobOutcome:
    """What the executor wrote to the row."""

    job: Job
    action: str
    error: str | None = None
    retry_at: datetime | None = None


class JobExecutor:
    """Runs one already-claimed job and records what happened.

    Claiming is not done here. That is the worker's job, and keeping the two
    apart is what lets every branch below be tested by handing this a `Job`
    and a handler that raises — no polling, no timing, no second process.
    """

    def __init__(
        self,
        *,
        jobs: JobRepository,
        uow: UnitOfWork,
        registry: JobRegistry,
        retry_policy: RetryPolicy | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._jobs = jobs
        self._uow = uow
        self._registry = registry
        self._retry = retry_policy or RetryPolicy()
        self._now = clock or _utcnow

    def run(self, job: Job, *, check_cancelled: CancellationCheck) -> JobOutcome:
        """Execute a claimed job. Never raises for an expected failure.

        A worker loop that had to catch exceptions itself would eventually
        meet one it did not expect and die holding a lease. Everything is
        converted to a written row here; only a failure to *write* escapes,
        and that one genuinely should stop the worker.
        """
        try:
            handler = self._registry.resolve(job.type)
            handler(JobContext(job=job, check_cancelled=check_cancelled))
        except JobCancelled:
            self._jobs.mark_cancelled(job.id, owner=job.locked_by, now=self._now())
            self._uow.commit()
            return JobOutcome(job=job, action="CANCELLED")
        except (KeyboardInterrupt, SystemExit):
            # An operator stopped the process mid-job. The lease would expire
            # and the reaper would recover this eventually, but "eventually"
            # is the lease duration — minutes of a queued job doing nothing
            # after a deploy. Requeue it now and re-raise so shutdown carries
            # on. It costs one attempt, which is consistent with counting at
            # claim time and is the honest record of what happened.
            now = self._now()
            self._jobs.fail(
                job.id,
                error="worker interrupted",
                retry_at=now,
                owner=job.locked_by,
                now=now,
            )
            self._uow.commit()
            raise
        except Exception as exc:
            return self._record_failure(job, exc)

        wrote = self._jobs.complete(job.id, owner=job.locked_by, now=self._now())
        self._uow.commit()
        if not wrote:
            # The lease was stolen while the handler ran, so another worker
            # owns this job now and nothing may be written over it. The work
            # this worker did is not lost — it is *duplicated*, and made
            # harmless by the consumer's idempotency key rather than by
            # anything the queue does. Reported rather than swallowed: a
            # worker regularly losing leases is a lease that is too short.
            return JobOutcome(job=job, action="LEASE_LOST")
        return JobOutcome(job=job, action="COMPLETED")

    def _record_failure(self, job: Job, exc: BaseException) -> JobOutcome:
        now = self._now()
        resolution = resolve_failure(
            exc,
            attempts=job.attempts,
            max_attempts=job.max_attempts,
            policy=self._retry,
            now=now,
        )
        # The class name is included because the message alone is often
        # ambiguous ("connection refused" from where?), and this string is
        # what somebody reads at 3am out of `SELECT last_error FROM jobs`.
        error = f"{type(exc).__name__}: {exc}"

        if resolution.action is FailureAction.CANCELLED:  # pragma: no cover - JobCancelled caught
            self._jobs.mark_cancelled(job.id, owner=job.locked_by, now=now)
            self._uow.commit()
            return JobOutcome(job=job, action="CANCELLED", error=error)

        wrote = self._jobs.fail(
            job.id,
            error=error,
            retry_at=resolution.retry_at,
            owner=job.locked_by,
            now=now,
        )
        self._uow.commit()
        if not wrote:
            return JobOutcome(job=job, action="LEASE_LOST", error=error)
        return JobOutcome(
            job=job,
            action="QUEUED" if resolution.action is FailureAction.RETRY else "DEAD",
            error=error,
            retry_at=resolution.retry_at,
        )


class JobQueue:
    """The producer-side façade: enqueue and cancel.

    Thin on purpose. It exists so services and routes have something to
    depend on that is not a repository, and so `request_cancellation` has one
    home rather than being re-implemented per resource.

    **It does not commit.** Enqueueing is always the last write of somebody
    else's transaction — that is the entire outbox argument in ADR-004 — so
    the caller's unit of work decides when it becomes real.
    """

    def __init__(self, *, jobs: JobRepository, clock: Callable[[], datetime] | None = None) -> None:
        self._jobs = jobs
        self._now = clock or _utcnow

    def enqueue(self, job: Job) -> Job:
        return self._jobs.enqueue(job)

    def get(self, job_id: UUID) -> Job | None:
        return self._jobs.get(job_id)

    def get_by_idempotency_key(self, key: str) -> Job | None:
        return self._jobs.get_by_idempotency_key(key)

    def request_cancellation(self, job_id: UUID) -> bool:
        return self._jobs.request_cancellation(job_id, now=self._now())

    def reap_expired_leases(self) -> int:
        return self._jobs.reap_expired_leases(now=self._now())


class JobReadService:
    """`GET /api/v1/jobs/{job_id}` — the receipt a `202` hands back, made
    redeemable (`01 roadmap.md` 15.4).

    A job has no `user_id` or `project_id` of its own (`domain/jobs.py`:
    `payload` is ids only, and which ids depends on `type`), so ownership is
    resolved the same way every other cross-cutting read in this codebase
    is: walk from whatever id the row actually carries to a project, and
    check its owner. `_OWNERSHIP_KEY` names, per job type, which payload key
    to start from and which chain resolves it — the one place that mapping
    lives, so a job type added without an entry here fails the coverage
    test below rather than silently leaking another owner's job into a 200.
    """

    def __init__(
        self,
        *,
        jobs: JobRepository,
        datasets: DatasetRepository,
        investigations: InvestigationRepository,
        plans: PlanRepository,
        projects: ProjectRepository,
    ) -> None:
        self._jobs = jobs
        self._datasets = datasets
        self._investigations = investigations
        self._plans = plans
        self._projects = projects

    def get_owned_job(self, *, job_id: UUID, user: User) -> Job:
        job = self._jobs.get(job_id)
        if job is None or not self._owned_by(job, user):
            # Missing and foreign collapse to one outcome, as everywhere
            # else — a distinguishable response would let a client enumerate
            # job ids belonging to other projects.
            raise NotFoundError("job not found")
        return job

    def _owned_by(self, job: Job, user: User) -> bool:
        if job.type == "profile_dataset":
            return self._owns_via_dataset_version(job.payload, user)
        if job.type in ("detect_leakage", "run_investigation", "resume_investigation"):
            return self._owns_via_investigation(job.payload, user)
        if job.type == "revise_plan":
            return self._owns_via_plan_version(job.payload, user)
        # Unreachable while every member of JOB_TYPES is handled above —
        # `test_every_job_type_resolves_an_owner` in the unit suite is what
        # actually enforces that, not this line.
        raise NotFoundError(f"no ownership resolver for job type {job.type!r}")

    def _owns_via_dataset_version(self, payload: Mapping[str, Any], user: User) -> bool:
        version = self._datasets.get_version(UUID(str(payload["dataset_version_id"])))
        if version is None:
            return False
        dataset = self._datasets.get(version.dataset_id)
        if dataset is None:
            return False
        return self._owns_project(dataset.project_id, user)

    def _owns_via_investigation(self, payload: Mapping[str, Any], user: User) -> bool:
        investigation = self._investigations.get(UUID(str(payload["investigation_id"])))
        if investigation is None:
            return False
        return self._owns_project(investigation.project_id, user)

    def _owns_via_plan_version(self, payload: Mapping[str, Any], user: User) -> bool:
        version = self._plans.get_version(UUID(str(payload["plan_version_id"])))
        if version is None:
            return False
        plan = self._plans.get_plan(version.plan_id)
        if plan is None:
            return False
        investigation = self._investigations.get(plan.investigation_id)
        if investigation is None:
            return False
        return self._owns_project(investigation.project_id, user)

    def _owns_project(self, project_id: UUID, user: User) -> bool:
        project = self._projects.get(project_id)
        return project is not None and project.owner_id == user.id


def _utcnow() -> datetime:
    return datetime.now(UTC)
