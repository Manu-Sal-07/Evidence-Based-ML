"""Reading an investigation's evidence graph.

Two GETs, and no POST. Evidence is **derived, never submitted**: every row is
computed from measurements by `collect_evidence` on the worker, and an
endpoint that let a client write one would make the citation layer as
trustworthy as its least careful caller. The absence of a write route is a
security property, not an unfinished feature.

Both routes authorize through the investigation's project and collapse "does
not exist" and "not yours" into the same 404 — the rule week 2 set and every
resource route has followed since.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Query
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser, EvidenceServiceDep
from app.domain.entities import Claim, ClaimEvidence, Evidence

router = APIRouter(prefix="/api/v1", tags=["evidence"])


class EvidenceResponse(BaseModel):
    """One evidence row, provenance included.

    The provenance fields are returned rather than hidden behind the payload
    because they are the point: a client that cannot see which dataset
    version and which sandbox image produced a number cannot check it, and an
    unfalsifiable number is not evidence.
    """

    id: UUID
    kind: str
    payload: dict[str, Any]
    tool: str
    tool_version: str
    parameters: dict[str, Any]
    dataset_version_id: UUID | None
    execution_id: UUID | None
    experiment_id: UUID | None
    created_at: datetime

    @classmethod
    def of(cls, evidence: Evidence) -> EvidenceResponse:
        return cls(
            id=evidence.id,
            kind=evidence.kind,
            payload=evidence.payload,
            tool=evidence.tool,
            tool_version=evidence.tool_version,
            parameters=evidence.parameters,
            dataset_version_id=evidence.dataset_version_id,
            execution_id=evidence.execution_id,
            experiment_id=evidence.experiment_id,
            created_at=evidence.created_at,
        )
        # `derivation_key` is deliberately not returned. It is an internal
        # idempotency key, and exposing it would invite a client to treat it
        # as an address — which would make changing how a row is keyed a
        # breaking API change.


class EvidenceLinkResponse(BaseModel):
    evidence_id: UUID
    relation: str
    weight: float | None


class ClaimResponse(BaseModel):
    """One claim and the evidence bearing on it.

    `created_by` is returned for the same reason `plan_versions.created_by`
    is: a reader deciding how much to trust a sentence needs to know whether
    a model or a human wrote it.
    """

    id: UUID
    text: str
    status: str
    confidence: float | None
    created_by: str
    created_at: datetime
    evidence: list[EvidenceLinkResponse]

    @classmethod
    def of(cls, claim: Claim, links: list[ClaimEvidence]) -> ClaimResponse:
        return cls(
            id=claim.id,
            text=claim.text,
            status=claim.status,
            confidence=claim.confidence,
            created_by=claim.created_by,
            created_at=claim.created_at,
            evidence=[
                EvidenceLinkResponse(
                    evidence_id=link.evidence_id, relation=link.relation, weight=link.weight
                )
                for link in links
            ],
        )


@router.get("/investigations/{investigation_id}/evidence", response_model=list[EvidenceResponse])
def list_evidence(
    investigation_id: UUID,
    user: CurrentUser,
    service: EvidenceServiceDep,
    kind: str | None = Query(
        default=None,
        max_length=64,
        description="Filter to one evidence kind, e.g. MODEL_COMPARISON.",
    ),
) -> list[EvidenceResponse]:
    """Every fact derived for this investigation, newest derivation last.

    `kind` filters in Python rather than in SQL, and that is a deliberate
    limit rather than an oversight: an investigation holds tens of evidence
    rows, not thousands, so a second query shape would buy nothing measurable
    and would need its own authorization path. If that stops being true the
    filter moves into the repository, where `evidence (investigation_id,
    kind)` is already the index waiting for it.
    """
    rows = service.list_evidence(investigation_id=investigation_id, user=user)
    return [EvidenceResponse.of(row) for row in rows if kind is None or row.kind == kind]


@router.get("/investigations/{investigation_id}/claims", response_model=list[ClaimResponse])
def list_claims(
    investigation_id: UUID,
    user: CurrentUser,
    service: EvidenceServiceDep,
) -> list[ClaimResponse]:
    """The claims made about this investigation, each with its evidence.

    Two queries — claims, then every edge for the investigation — grouped in
    memory. The obvious alternative, one query per claim for its edges, is
    the N+1 that makes a page slower with every claim it has to render.
    """
    claims, links = service.list_claims(investigation_id=investigation_id, user=user)
    by_claim: dict[UUID, list[ClaimEvidence]] = defaultdict(list)
    for link in links:
        by_claim[link.claim_id].append(link)
    return [ClaimResponse.of(claim, by_claim.get(claim.id, [])) for claim in claims]
