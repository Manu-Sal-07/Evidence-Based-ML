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
from sqlalchemy.orm import Session

from app.agents.nodes import NodeContext
from app.agents.planner import Planner
from app.agents.runner import InvestigationRunner
from app.application.plans import PlanService
from app.config import Settings
from app.domain.llm import LLMPort
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyExecutionRepository,
    SqlAlchemyInvestigationRepository,
    SqlAlchemyPlanRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyProjectRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.langgraph.checkpointer import build_checkpointer, checkpointer_pool


def plan_service_factory(planner: Planner | None) -> Callable[[Session], PlanService]:
    """A factory of factories: bind the planner, leave the session open.

    Nodes need to build a service per session, and the planner is process-wide
    — so the planner is closed over here and the session is supplied later.
    """

    def build(session: Session) -> PlanService:
        return PlanService(
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            datasets=SqlAlchemyDatasetRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            projects=SqlAlchemyProjectRepository(session),
            executions=SqlAlchemyExecutionRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
            planner=planner,
        )

    return build


@contextmanager
def investigation_runner(
    *,
    settings: Settings,
    engine: Engine,
    llm: LLMPort,
    run_checkpointer_setup: bool = False,
) -> Iterator[InvestigationRunner]:
    """Assemble a runner, and tear its pool down afterwards.

    A context manager because the checkpointer owns a connection pool and a
    process that runs one graph then exits must not leave it open — those
    connections count against the same cluster-wide `max_connections` ceiling
    week 1 warned about.
    """
    planner = Planner(llm)
    build_service = plan_service_factory(planner)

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
            ),
            checkpointer=checkpointer,
            session_factory=session_factory,
            plan_service_factory=build_service,
        )
