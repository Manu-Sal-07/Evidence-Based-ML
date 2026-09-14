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
from uuid import UUID

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app.agents.runner import InvestigationRunner
from app.application.jobs import JobContext
from app.application.profiling import ProfilingService
from app.domain.errors import InvalidInputError
from app.domain.repositories import ObjectStore
from app.domain.sandbox import SandboxPort
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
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
