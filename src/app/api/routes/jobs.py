"""`GET /api/v1/jobs/{job_id}` — the receipt a `202` hands back, redeemable.

`01 roadmap.md` 15.4: "every `202 Accepted` hands back a `job_id` that
nothing in the system can query. A receipt nobody can redeem is not a
receipt." One read-only route; every write to a `jobs` row happens on the
worker.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser, JobReadServiceDep
from app.domain.jobs import Job

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


class JobResponse(BaseModel):
    id: UUID
    type: str
    status: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int
    last_error: str | None
    created_at: datetime
    updated_at: datetime | None

    @classmethod
    def of(cls, job: Job) -> JobResponse:
        return cls(
            id=job.id,
            type=job.type,
            status=job.status,
            payload=dict(job.payload),
            attempts=job.attempts,
            max_attempts=job.max_attempts,
            last_error=job.last_error,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )


@router.get("/{job_id}", response_model=JobResponse)
def get_job(job_id: UUID, user: CurrentUser, service: JobReadServiceDep) -> JobResponse:
    # Same indistinguishable 404 as every other resource: a job belonging to
    # another project reads identically to one that never existed.
    return JobResponse.of(service.get_owned_job(job_id=job_id, user=user))
