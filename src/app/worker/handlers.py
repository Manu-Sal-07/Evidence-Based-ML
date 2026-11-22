"""The three job handlers.

Each is a thin adapter: pull ids out of the payload, build the service, call
the one function that already existed, and let the exception policy in
`application/jobs.py` decide what a failure means. That thinness is the point
— the bodies were written in weeks 4 and 7 and driven by the scripts in
`scripts/`, so week 8 changes **who triggers the work, not what the work is**.

Handlers return `None`. Returning normally means COMPLETED, and it means that
even when the run recorded a *domain* failure on the way — the planner
produced nothing valid, the graph parked the investigation in `NEEDS_LLM`.
That is a result the user can see and act on, not a queue failure, and
retrying it would re-bill the same LLM calls to reach the same conclusion.
Only an unexpected exception or a `ServiceUnavailableError` reaches the retry
path.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.agents.metering import RecordAgentRun, agent_run_scope
from app.agents.runner import InvestigationRunner
from app.application.jobs import JobContext
from app.application.leakage import LeakageService
from app.application.plans import PlanService
from app.application.profiling import ProfilingService
from app.domain.errors import InvalidInputError
from app.domain.jobs import run_investigation_job
from app.domain.repositories import ObjectStore
from app.domain.sandbox import SandboxPort
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyInvestigationRepository,
    SqlAlchemyJobRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.logging import get_logger

_log = get_logger("app.worker.handlers")


def _required_uuid(ctx: JobContext, key: str) -> UUID:
    """Read one id out of the payload, refusing anything malformed.

    A payload is a JSONB document written by a producer that may be several
    releases older than this worker, so it is validated rather than trusted.
    `InvalidInputError` is deliberate: a payload that cannot be parsed will
    not parse any better in thirty seconds, so `classify_failure` sends it
    straight to DEAD instead of burning the retry budget on it.
    """
    raw = ctx.job.payload.get(key)
    if not isinstance(raw, str):
        raise InvalidInputError(f"job payload is missing {key!r}")
    try:
        return UUID(raw)
    except ValueError as exc:
        raise InvalidInputError(f"job payload has a malformed {key!r}") from exc


def profile_dataset_handler(
    *, engine: Engine, object_store: ObjectStore, sandbox: SandboxPort
) -> Callable[[JobContext], None]:
    """`hld.md` §4.2 — the async half of upload.

    Idempotent without any check of its own: `dataset_profiles` is UNIQUE per
    dataset version and `ProfilingService.profile_version` returns the stored
    profile when one exists. A redelivered job therefore reads a row instead
    of re-parsing a 100MB CSV, which is what "at-least-once delivery plus an
    idempotent consumer" means in practice for this job type.

    Since week 9 the parse itself happens **inside the sandbox** rather than in
    this process, which is what closed `threat-model.md` §90.1. The worker
    still downloads the object — it has the credentials and the container must
    not — and hands the container a file on a read-only mount.
    """

    def handle(ctx: JobContext) -> None:
        dataset_version_id = _required_uuid(ctx, "dataset_version_id")
        ctx.check_cancelled()
        with Session(engine, expire_on_commit=False) as session:
            service = ProfilingService(
                datasets=SqlAlchemyDatasetRepository(session),
                profiles=SqlAlchemyProfileRepository(session),
                object_store=object_store,
                sandbox=sandbox,
                uow=SqlAlchemyUnitOfWork(session),
            )
            result = service.profile_version(dataset_version_id=dataset_version_id)
        _log.info(
            "job.profile_dataset.done",
            dataset_version_id=str(dataset_version_id),
            was_cached=result.was_cached,
            findings=len(result.findings),
        )

    return handle


def detect_leakage_handler(
    *, engine: Engine, object_store: ObjectStore, sandbox: SandboxPort
) -> Callable[[JobContext], None]:
    """Run the leakage detectors, then hand the investigation to the graph.

    **Week 12.5 exists because nothing called the detectors.** They were
    built in week 5, measured against a labelled suite (recall 1.000,
    precision 0.857) and wired into plan validation as a hard gate — but
    `LeakageService.detect` had no caller anywhere in `src/`, so
    `leakage_summary()` returned empty for every real investigation and that
    gate never fired once outside a test. This handler is the caller.

    **Why the graph job is enqueued before detection runs.** Both writes must
    land in one transaction, or the system has a state it cannot recover
    from: findings committed with no graph job leaves the investigation
    parked forever, and a graph job committed without findings is worse —
    `investigate_dataset` would read an empty finding set and approve a plan
    against a leakage check that never ran. Adding the job to this session
    first and letting `detect()`'s own commit carry both means either both
    exist or neither does, and a failure simply retries. It is `hld.md`
    §4.4's third-write pattern, applied to a different pair of rows.

    Ordering is safe: an uncommitted job row is invisible to the worker that
    would claim it, so the graph can only ever start after the findings it
    reads are durable.
    """

    def handle(ctx: JobContext) -> None:
        investigation_id = _required_uuid(ctx, "investigation_id")
        ctx.check_cancelled()
        with Session(engine, expire_on_commit=False) as session:
            investigations = SqlAlchemyInvestigationRepository(session)
            investigation = investigations.get(investigation_id)
            if investigation is None:
                raise InvalidInputError("investigation not found")

            spec = investigation.problem_spec or {}
            target = spec.get("target")
            task_type = spec.get("task_type")
            if not isinstance(target, str) or not isinstance(task_type, str):
                # `create_investigation` validates the spec before the row is
                # written, so this is a corrupted row rather than an expected
                # branch — `InvalidInputError` sends it straight to DEAD
                # instead of retrying a decision that cannot change.
                raise InvalidInputError("investigation has no usable problem spec")
            time_column = spec.get("time_column")

            # Enqueued first, committed by `detect()` below. See the docstring.
            jobs = SqlAlchemyJobRepository(session)
            graph_job = jobs.enqueue(
                run_investigation_job(investigation_id=investigation_id, now=datetime.now(UTC))
            )

            service = LeakageService(
                datasets=SqlAlchemyDatasetRepository(session),
                profiles=SqlAlchemyProfileRepository(session),
                object_store=object_store,
                sandbox=sandbox,
                uow=SqlAlchemyUnitOfWork(session),
            )
            result = service.detect(
                dataset_version_id=investigation.dataset_version_id,
                task_type=task_type,
                target=target,
                time_column=time_column if isinstance(time_column, str) else None,
            )

        critical = sum(1 for f in result.findings if f.severity == "critical")
        _log.info(
            "job.detect_leakage.done",
            investigation_id=str(investigation_id),
            findings=len(result.findings),
            critical=critical,
            next_job_id=str(graph_job.id),
        )

    return handle


def run_investigation_handler(
    *, runner_factory: Callable[[], AbstractContextManager[InvestigationRunner]]
) -> Callable[[JobContext], None]:
    """Drive the graph from the start to the approval interrupt.

    The runner is built per job rather than once per process, because it owns
    a checkpointer connection pool and a worker that sat idle overnight would
    otherwise hold those connections against `max_connections` the whole time
    for nothing.

    Cancellation is checked before starting and not during: the graph's own
    interrupt boundary is the next safe stopping point, and tearing a
    super-step in half would leave a checkpoint describing a state no node
    produced. Week 11's longer graphs get a per-node check.
    """

    def handle(ctx: JobContext) -> None:
        investigation_id = _required_uuid(ctx, "investigation_id")
        ctx.check_cancelled()
        with runner_factory() as runner:
            outcome = runner.start(investigation_id)
        _log.info(
            "job.run_investigation.done",
            investigation_id=str(investigation_id),
            paused_for_approval=outcome.paused_for_approval,
            errors=list(outcome.error_codes),
        )

    return handle


def resume_investigation_handler(
    *, runner_factory: Callable[[], AbstractContextManager[InvestigationRunner]]
) -> Callable[[JobContext], None]:
    """The second half of `hld.md` §4.4, finally triggered by a job.

    This handler is the sentence week 7 was building toward: the process that
    resumes a run shares nothing with the process that started it, and now
    nothing with the process that *approved* it either. It is handed an id by
    a row, loads a checkpoint, and continues a computation another machine
    began.

    Idempotent because a redelivery re-enters a node that may have partially
    completed: `executions.started_at` is written with `coalesce` and never
    overwritten, and `executions.idempotency_key` is unique, so a second
    delivery cannot produce a second run.
    """

    def handle(ctx: JobContext) -> None:
        investigation_id = _required_uuid(ctx, "investigation_id")
        ctx.check_cancelled()
        with runner_factory() as runner:
            outcome = runner.resume(investigation_id)
        _log.info(
            "job.resume_investigation.done",
            investigation_id=str(investigation_id),
            resumed_to=outcome.state.current_node,
            errors=list(outcome.error_codes),
        )

    return handle


def revise_plan_handler(
    *,
    engine: Engine,
    plan_service_factory: Callable[[Session], PlanService],
    record_agent_run: RecordAgentRun | None = None,
) -> Callable[[JobContext], None]:
    """Week 13's Engineer Override — the job `POST /plans/{id}/revise` enqueues.

    `plan_service_factory` is built in `worker/composition.py` from
    `agents.composition.plan_service_factory`, the same factory
    `investigation_runner` closes over for the graph's own planner-equipped
    `PlanService`. There is deliberately no separate construction path here:
    a second way to wire a `Planner` is a second place ADR-010's stub default
    could be forgotten.

    No graph, no checkpointer. Unlike `run_investigation`/`resume_investigation`,
    this does not touch `agents.runner` at all — a human revision is not a
    step in the graph's own state machine, it is a plan mutation the graph
    happens to be paused downstream of, so `PlanService.apply_human_revision`
    is called directly against a plain session.

    **Metered as a step of its own, `human_revision`.** Not a graph node, but
    it calls the planner — twice, if the first answer fails validation — and
    week 14's rule is that every model call is attributable to a step of an
    investigation. Named apart from the graph's `revise_plan` so the ledger
    can tell a human's requested change from the Skeptic's automatic one.
    """

    def handle(ctx: JobContext) -> None:
        plan_version_id = _required_uuid(ctx, "plan_version_id")
        requested_change = ctx.job.payload.get("requested_change")
        reason = ctx.job.payload.get("reason")
        if not isinstance(requested_change, str) or not isinstance(reason, str):
            raise InvalidInputError("job payload is missing requested_change or reason")
        ctx.check_cancelled()
        with Session(engine, expire_on_commit=False) as session:
            service = plan_service_factory(session)
            investigation_id = service.investigation_id_for_plan_version(plan_version_id)
            if investigation_id is None:
                raise InvalidInputError("plan version not found")
            with agent_run_scope(
                investigation_id=investigation_id,
                node="human_revision",
                kind="LLM",
                record=record_agent_run,
            ):
                result = service.apply_human_revision(
                    plan_version_id=plan_version_id,
                    requested_change=requested_change,
                    reason=reason,
                )
        _log.info(
            "job.revise_plan.done",
            plan_version_id=str(plan_version_id),
            applied=result is not None,
            new_version=result.version.version if result is not None else None,
        )

    return handle
