"""What each step of an investigation cost, and how long it took.

`01 roadmap.md` 14.4. One GET. Money appears here and nowhere upstream: the
database holds token counts, and `domain/usage.py` multiplies them by the
configured rates while this response is being built. Decimal amounts are
serialised as strings so a client never parses a price through a float.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.dependencies.auth import AgentRunServiceDep, CurrentUser
from app.domain.usage import run_cost

router = APIRouter(prefix="/api/v1", tags=["agent-runs"])


class AgentRunResponse(BaseModel):
    id: UUID
    node: str
    kind: str
    status: str
    error: str | None
    model: str | None
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    duration_ms: int
    started_at: datetime
    # None means "spent tokens on a model with no configured rate" — never
    # "free". A step that spent nothing is an exact "0.000000".
    estimated_cost_usd: str | None


class UsageTotalsResponse(BaseModel):
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    step_duration_ms: int
    estimated_cost_usd: str | None
    unpriced_models: list[str]


class InvestigationRunsResponse(BaseModel):
    runs: list[AgentRunResponse]
    totals: UsageTotalsResponse


def _money(value: Decimal | None) -> str | None:
    return None if value is None else f"{value:f}"


@router.get(
    "/investigations/{investigation_id}/runs",
    response_model=InvestigationRunsResponse,
)
def list_investigation_runs(
    investigation_id: UUID,
    user: CurrentUser,
    service: AgentRunServiceDep,
) -> InvestigationRunsResponse:
    """Every node execution, oldest first, with a total.

    A node can appear more than once, and that is information rather than
    noise: `revise_plan` after a Skeptic rejection, or any node whose job was
    redelivered after a lease expired — which really did run, and really did
    spend, twice.
    """
    usage = service.usage_for_investigation(investigation_id=investigation_id, user=user)
    rates = service.rates()
    totals = usage.totals
    return InvestigationRunsResponse(
        runs=[
            AgentRunResponse(
                id=run.id,
                node=run.node,
                kind=run.kind,
                status=run.status,
                error=run.error,
                model=run.model,
                llm_calls=run.llm_calls,
                prompt_tokens=run.prompt_tokens,
                completion_tokens=run.completion_tokens,
                duration_ms=run.duration_ms,
                started_at=run.started_at,
                estimated_cost_usd=_money(run_cost(run, rates)),
            )
            for run in usage.runs
        ],
        totals=UsageTotalsResponse(
            llm_calls=totals.llm_calls,
            prompt_tokens=totals.prompt_tokens,
            completion_tokens=totals.completion_tokens,
            step_duration_ms=totals.step_duration_ms,
            estimated_cost_usd=_money(totals.estimated_cost_usd),
            unpriced_models=list(totals.unpriced_models),
        ),
    )
