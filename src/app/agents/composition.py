"""Building a runner from settings.

The composition root for graph work. It is the one place that knows how to put
`agents`, `application` and `infrastructure` together, which is what lets each
of them stay ignorant of the others' dependencies.

There is deliberately no FastAPI `Depends` provider here. A graph run calls an
LLM and, from week 9, trains models — minutes of work, which CLAUDE.md §6
forbids inside a request. The only callers are `scripts/run_investigation.py`,
`scripts/resume_investigation.py` and, from week 8, the worker. The same
structural approach that left `PlanService` without a planner at the API edge:
if no route can construct it, no route can start it by accident.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.agents.decision import Decision as DecisionNarrator
from app.agents.metering import RecordAgentRun, metered
from app.agents.nodes import NodeContext
from app.agents.planner import Planner
from app.agents.runner import InvestigationRunner
from app.application.audit import AuditTrail
from app.application.decision import DecisionService
from app.application.evidence import EvidenceService
from app.application.execution import ExecutionService
from app.application.plans import PlanService
from app.application.skeptic import SkepticService
from app.config import Settings
from app.domain.entities import AgentRun
from app.domain.llm import LLMPort
from app.domain.sandbox import SandboxPort
from app.infrastructure.db.repositories import (
    SqlAlchemyAgentRunRepository,
    SqlAlchemyAuditLogRepository,
    SqlAlchemyDatasetRepository,
    SqlAlchemyDecisionRepository,
    SqlAlchemyEvidenceRepository,
    SqlAlchemyExecutionRepository,
    SqlAlchemyExperimentRepository,
    SqlAlchemyInvestigationRepository,
    SqlAlchemyJobRepository,
    SqlAlchemyPlanRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyProjectRepository,
    SqlAlchemySkepticReportRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.langgraph.checkpointer import build_checkpointer, checkpointer_pool
from app.infrastructure.logging import get_logger
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.launcher import DockerSandbox
from app.sandbox.limits import SandboxLimits

_log = get_logger("app.agents.composition")


def plan_service_factory(planner: Planner | None) -> Callable[[Session], PlanService]:
    """A factory of factories: bind the planner, leave the session open.

    Nodes need to build a service per session, and the planner is process-wide
    — so the planner is closed over here and the session is supplied later.
    """

    def build(session: Session) -> PlanService:
        uow = SqlAlchemyUnitOfWork(session)
        return PlanService(
            # No correlation id: the worker binds one per job for logging, but
            # nothing the worker calls on this service writes an audit row.
            audit=AuditTrail(
                entries=SqlAlchemyAuditLogRepository(session), uow=uow, correlation_id=None
            ),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            datasets=SqlAlchemyDatasetRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            projects=SqlAlchemyProjectRepository(session),
            executions=SqlAlchemyExecutionRepository(session),
            jobs=SqlAlchemyJobRepository(session),
            uow=uow,
            planner=planner,
        )

    return build


def execution_service_factory(
    *, settings: Settings, sandbox: SandboxPort | None = None
) -> Callable[[Session], ExecutionService]:
    """Bind the sandbox adapter, leave the session open.

    `sandbox` is injectable so a test can substitute a fake and exercise the
    persistence path — experiments, folds, metrics, exit reasons — without a
    Docker daemon. The isolation properties get their own tests against a real
    container; mixing the two would make every persistence test depend on an
    image build.
    """
    adapter = sandbox or DockerSandbox(
        image=settings.sandbox_image,
        limits=SandboxLimits(
            memory_mb=settings.sandbox_memory_mb,
            cpus=settings.sandbox_cpus,
            pids_limit=settings.sandbox_pids_limit,
            tmpfs_mb=settings.sandbox_tmpfs_mb,
            timeout_seconds=settings.sandbox_timeout_seconds,
            kill_grace_seconds=settings.sandbox_kill_grace_seconds,
        ),
        host_scratch_dir=settings.sandbox_scratch_dir,
    )
    object_store = S3ObjectStore(settings)

    def build(session: Session) -> ExecutionService:
        return ExecutionService(
            executions=SqlAlchemyExecutionRepository(session),
            experiments=SqlAlchemyExperimentRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            datasets=SqlAlchemyDatasetRepository(session),
            object_store=object_store,
            sandbox=adapter,
            sandbox_image=settings.sandbox_image,
            uow=SqlAlchemyUnitOfWork(session),
        )

    return build


def evidence_service_factory() -> Callable[[Session], EvidenceService]:
    """Build an evidence service per session.

    No settings, no adapter, no client — the whole use case is reads from
    Postgres, pure arithmetic and one transaction. That short parameter list
    is itself the argument that `collect_evidence` is deterministic: there is
    nothing here to inject a model into.
    """

    def build(session: Session) -> EvidenceService:
        return EvidenceService(
            evidence=SqlAlchemyEvidenceRepository(session),
            executions=SqlAlchemyExecutionRepository(session),
            experiments=SqlAlchemyExperimentRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            projects=SqlAlchemyProjectRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
        )

    return build


def skeptic_service_factory() -> Callable[[Session], SkepticService]:
    """Build a Skeptic service per session.

    No settings, no LLM, no adapter — same reasoning as
    `evidence_service_factory`: the deterministic core of `skeptic` cannot be
    handed a model even by accident, because the constructor has no
    parameter for one. Narration is wired separately, directly onto
    `NodeContext.llm`, and called from the node.
    """

    def build(session: Session) -> SkepticService:
        return SkepticService(
            evidence=SqlAlchemyEvidenceRepository(session),
            executions=SqlAlchemyExecutionRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            projects=SqlAlchemyProjectRepository(session),
            reports=SqlAlchemySkepticReportRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
        )

    return build


def decision_service_factory(llm: LLMPort) -> Callable[[Session], DecisionService]:
    """Bind the narrator, leave the session open.

    Unlike `SkepticService`, `DecisionService` *does* take a narrator — its
    prose (`reasoning`, `tradeoffs`, `limitations`, `next_steps`) is
    structured output that needs the reprompt-once-then-fail parsing
    `agents/decision.py::Decision` implements, not a single best-effort
    completion. `recommendation` and `confidence` are still computed before
    the narrator is ever called; see `domain/decision.py`.
    """
    narrator = DecisionNarrator(llm)

    def build(session: Session) -> DecisionService:
        return DecisionService(
            decisions=SqlAlchemyDecisionRepository(session),
            evidence=SqlAlchemyEvidenceRepository(session),
            executions=SqlAlchemyExecutionRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            projects=SqlAlchemyProjectRepository(session),
            reports=SqlAlchemySkepticReportRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
            narrator=narrator,
        )

    return build


def agent_run_recorder(session_factory: Callable[[], Session]) -> RecordAgentRun:
    """Write one `agent_runs` row in a session of its own.

    Its own session, never the node's: the node's transaction may already
    have rolled back, and the tokens it spent must be recorded anyway.

    A connection failure is logged and the row dropped rather than raised.
    The alternative is worse in a specific way: raising fails the job, the
    queue redelivers it, and the node runs — and pays — again, to replace a
    row that only records what it paid. An `IntegrityError` still raises: it
    means a constraint caught a bug, such as a DETERMINISTIC node that
    reached a model, and that should be loud.
    """

    def record(run: AgentRun) -> None:
        try:
            with session_factory() as session:
                SqlAlchemyAgentRunRepository(session).add(run)
                session.commit()
        except OperationalError:
            _log.exception("agent_run.record_dropped", node=run.node)

    return record


@contextmanager
def investigation_runner(
    *,
    settings: Settings,
    engine: Engine,
    llm: LLMPort,
    run_checkpointer_setup: bool = False,
    sandbox: SandboxPort | None = None,
) -> Iterator[InvestigationRunner]:
    """Assemble a runner, and tear its pool down afterwards.

    A context manager because the checkpointer owns a connection pool and a
    process that runs one graph then exits must not leave it open — those
    connections count against the same cluster-wide `max_connections` ceiling
    week 1 warned about.
    """
    # Wrapped here, once, for every node that reaches a model — the planner,
    # the Skeptic's narration and the Decision's. `metered` is idempotent, so a
    # caller that already wrapped cannot make every token count twice.
    llm = metered(llm)
    planner = Planner(llm)
    build_service = plan_service_factory(planner)
    build_executor = execution_service_factory(settings=settings, sandbox=sandbox)

    def session_factory() -> Session:
        # `expire_on_commit=False`, matching every other session in the
        # codebase: a node reading an attribute after its own commit must not
        # trigger a second SELECT against a session it is about to close.
        return Session(engine, expire_on_commit=False)

    with checkpointer_pool(settings) as pool:
        checkpointer = build_checkpointer(pool, run_setup=run_checkpointer_setup)
        yield InvestigationRunner(
            context=NodeContext(
                session_factory=session_factory,
                plan_service_factory=build_service,
                planner=planner,
                execution_service_factory=build_executor,
                evidence_service_factory=evidence_service_factory(),
                skeptic_service_factory=skeptic_service_factory(),
                decision_service_factory=decision_service_factory(llm),
                llm=llm,
                record_agent_run=agent_run_recorder(session_factory),
            ),
            checkpointer=checkpointer,
            session_factory=session_factory,
            plan_service_factory=build_service,
        )
