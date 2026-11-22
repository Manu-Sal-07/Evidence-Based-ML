"""Reading what an investigation's steps cost and how long they took.

Read-only. `agent_runs` rows are written by the worker, one per node
execution (`agents/metering.py`), and nothing reachable over HTTP writes
them — a cost ledger a client could append to would be a ledger nobody can
believe.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from uuid import UUID

from app.domain.entities import AgentRun, User
from app.domain.errors import NotFoundError
from app.domain.repositories import (
    AgentRunRepository,
    InvestigationRepository,
    ProjectRepository,
)
from app.domain.usage import TokenRate, UsageTotals, summarize


@dataclass(frozen=True)
class InvestigationUsage:
    runs: list[AgentRun]
    totals: UsageTotals


class AgentRunService:
    def __init__(
        self,
        *,
        runs: AgentRunRepository,
        investigations: InvestigationRepository,
        projects: ProjectRepository,
        rates: Mapping[str, TokenRate],
    ) -> None:
        self._runs = runs
        self._investigations = investigations
        self._projects = projects
        self._rates = rates

    def usage_for_investigation(self, *, investigation_id: UUID, user: User) -> InvestigationUsage:
        self._authorized_investigation(investigation_id, user)
        runs = self._runs.list_for_investigation(investigation_id)
        return InvestigationUsage(runs=runs, totals=summarize(runs, self._rates))

    def rates(self) -> Mapping[str, TokenRate]:
        return self._rates

    def _authorized_investigation(self, investigation_id: UUID, user: User) -> None:
        # The same two hops, collapsing to the same 404, as every other
        # investigation-scoped read (`SkepticService`, `EvidenceService`).
        # Cost is not less sensitive than a verdict: which models a team runs,
        # and how much it spends, is somebody's business and not everybody's.
        investigation = self._investigations.get(investigation_id)
        if investigation is None:
            raise NotFoundError("investigation not found")
        project = self._projects.get(investigation.project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("investigation not found")
