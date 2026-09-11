"""Profile and findings reads.

Reads only, by design. Profiling itself is minutes of CPU and belongs on the
queue (`hld.md` §4.2); there is no endpoint here that triggers it, and no
dependency wired that could. Until week 8 gives the upload a job to enqueue,
an unprofiled version simply 404s here.

The cache lives at this layer rather than inside the repository on purpose.
A repository that silently returned cached rows would make every caller —
including the week-8 worker, which must read the true row to decide whether
work is needed — subject to a cache it did not ask for. Here the choice is
visible in the one place it applies: a read on behalf of a user who has
already been authorized.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser, ProfileReadServiceDep
from app.domain.entities import DatasetFinding

router = APIRouter(prefix="/api/v1/dataset-versions", tags=["profiles"])


class ProfileResponse(BaseModel):
    dataset_version_id: UUID
    profiler_version: str
    computed_at: datetime
    profile: dict[str, Any]


class FindingResponse(BaseModel):
    id: UUID
    code: str
    severity: str
    column_name: str | None
    confidence: float | None
    detail: dict[str, Any]
    detector: str
    detector_version: str

    @classmethod
    def of(cls, finding: DatasetFinding) -> FindingResponse:
        return cls(
            id=finding.id,
            code=finding.code,
            severity=finding.severity,
            column_name=finding.column_name,
            confidence=finding.confidence,
            detail=finding.detail,
            detector=finding.detector,
            detector_version=finding.detector_version,
        )


@router.get("/{dataset_version_id}/profile", response_model=ProfileResponse)
def get_profile(
    dataset_version_id: UUID,
    request: Request,
    user: CurrentUser,
    service: ProfileReadServiceDep,
) -> ProfileResponse:
    """Read-through cache over an immutable row.

    Authorization runs **before** the cache is consulted, every time. Serving
    a cache hit without the ownership check would be an IDOR that only
    appears under load — the first (uncached) request would 404 correctly and
    the second would leak. Ordering it this way makes that impossible, at the
    cost of the database round-trips the check itself needs.
    """
    service.authorize(dataset_version_id=dataset_version_id, user=user)

    cache = request.app.state.profile_cache
    cached = cache.get(dataset_version_id)
    if cached is not None:
        return ProfileResponse.model_validate(cached)

    profile = service.get_profile(dataset_version_id=dataset_version_id, user=user)
    response = ProfileResponse(
        dataset_version_id=profile.dataset_version_id,
        profiler_version=profile.profiler_version,
        computed_at=profile.computed_at,
        profile=profile.profile,
    )
    # Populated after the response is built, so whatever is cached is exactly
    # what a cache hit will return — caching the entity and re-serialising on
    # hit would let the two paths drift apart.
    cache.set(dataset_version_id, response.model_dump(mode="json"))
    return response


@router.get("/{dataset_version_id}/findings", response_model=list[FindingResponse])
def list_findings(
    dataset_version_id: UUID,
    user: CurrentUser,
    service: ProfileReadServiceDep,
) -> list[FindingResponse]:
    """Deliberately uncached.

    Unlike the profile, this list is *not* immutable: week 5's leakage
    detectors add findings to a version once a target is known, and a
    re-profile replaces them. The moment a cached value can change behind the
    cache's back, the invalidation problem is real — so the honest answer is
    not to cache it rather than to cache it and hope. The composite index on
    `(dataset_version_id, severity)` is what makes this read cheap instead.
    """
    findings = service.list_findings(dataset_version_id=dataset_version_id, user=user)
    return [FindingResponse.of(finding) for finding in findings]
