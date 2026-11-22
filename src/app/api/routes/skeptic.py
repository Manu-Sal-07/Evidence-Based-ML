"""Reading the Skeptic's reports and the investigation's final decision.

Three GETs, no writes — the same shape `api/routes/evidence.py` follows, and
for the same reason: a verdict and a decision are derived, never submitted.
Both `skeptic_reports` and `decisions` are produced only by the graph, on the
worker, and an endpoint that let a client write either would make the two
rows this whole product's trust claim rests on as trustworthy as their least
careful caller.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser, DecisionServiceDep, SkepticServiceDep
from app.domain.entities import Decision, SkepticReport

router = APIRouter(prefix="/api/v1", tags=["skeptic"])


class SkepticReportResponse(BaseModel):
    id: UUID
    execution_id: UUID
    verdict: str
    findings: list[dict[str, Any]]
    narrative: str | None
    policy_version: str
    created_at: datetime

    @classmethod
    def of(cls, report: SkepticReport) -> SkepticReportResponse:
        return cls(
            id=report.id,
            execution_id=report.execution_id,
            verdict=report.verdict,
            findings=report.findings,
            narrative=report.narrative,
            policy_version=report.policy_version,
            created_at=report.created_at,
        )


class DecisionResponse(BaseModel):
    id: UUID
    recommendation: str
    confidence: str
    reasoning: str
    tradeoffs: list[str]
    limitations: list[str]
    next_steps: list[str]
    cited_evidence: list[UUID]
    created_at: datetime

    @classmethod
    def of(cls, decision: Decision) -> DecisionResponse:
        return cls(
            id=decision.id,
            recommendation=decision.recommendation,
            confidence=decision.confidence,
            reasoning=decision.reasoning,
            tradeoffs=decision.tradeoffs,
            limitations=decision.limitations,
            next_steps=decision.next_steps,
            cited_evidence=decision.cited_evidence,
            created_at=decision.created_at,
        )


@router.get(
    "/investigations/{investigation_id}/skeptic-reports",
    response_model=list[SkepticReportResponse],
)
def list_skeptic_reports(
    investigation_id: UUID,
    user: CurrentUser,
    service: SkepticServiceDep,
) -> list[SkepticReportResponse]:
    """Every attempt this investigation's candidate went through, oldest first.

    Usually one row. More than one means the candidate was revised — each
    revision trains and gets judged again, and this is the record of every
    verdict along the way, not just the last one.
    """
    reports = service.list_for_investigation(investigation_id=investigation_id, user=user)
    return [SkepticReportResponse.of(report) for report in reports]


@router.get(
    "/investigations/{investigation_id}/decision",
    response_model=DecisionResponse | None,
)
def get_decision(
    investigation_id: UUID,
    user: CurrentUser,
    service: DecisionServiceDep,
) -> DecisionResponse | None:
    """The investigation's one final answer, or `null` if it has not reached one.

    `null` rather than 404 for "not decided yet": the investigation itself
    exists and is a legitimate thing to be looking at, mid-run — the missing
    thing is the decision, which is data the response can say directly
    rather than a status code the client has to interpret.
    """
    decision = service.get_for_investigation(investigation_id=investigation_id, user=user)
    return DecisionResponse.of(decision) if decision is not None else None
