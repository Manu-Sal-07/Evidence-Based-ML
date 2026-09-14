"""Dataset upload and listing.

Nested under a project because ownership flows through it: `hld.md` §4.1
specifies `POST /api/v1/projects/{project_id}/datasets`, and the project is
what the authorization check resolves against.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser, DatasetServiceDep
from app.api.dependencies.rate_limit import rate_limit
from app.domain.entities import Dataset

router = APIRouter(prefix="/api/v1/projects", tags=["datasets"])


class DatasetResponse(BaseModel):
    id: UUID
    project_id: UUID
    name: str
    created_at: datetime

    @classmethod
    def of(cls, dataset: Dataset) -> DatasetResponse:
        return cls(
            id=dataset.id,
            project_id=dataset.project_id,
            name=dataset.name,
            created_at=dataset.created_at,
        )


class DatasetVersionResponse(BaseModel):
    version: int
    size_bytes: int
    # Hex rather than raw bytes: this is what a client can compare against
    # its own `sha256sum` output, which is the point of exposing it at all.
    checksum_sha256: str


class UploadResponse(BaseModel):
    dataset: DatasetResponse
    version: DatasetVersionResponse
    status: str
    #: The profiling job enqueued in the same transaction. Returned so a 202
    #: is a receipt rather than a promise: the caller has something concrete
    #: to point at when asking "did the work I was accepted for happen?".
    job_id: UUID | None = None


@router.post(
    "/{project_id}/datasets",
    # 202, not 201, and `hld.md` §4.1 has said so since week 0. The
    # distinction is not pedantry: 201 claims the resource is complete, and
    # this one is not — it has been stored and a profiling job has been
    # enqueued, and the useful part (the profile, the leakage findings)
    # happens in another process, later. Saying 202 is how the API tells the
    # truth about that.
    status_code=status.HTTP_202_ACCEPTED,
    response_model=UploadResponse,
    # Uploads are expensive: they consume bandwidth, disk and object storage
    # before any of the work is useful. Fails closed — without a working
    # limiter there is no ceiling on what one caller can push.
    dependencies=[Depends(rate_limit(bucket="upload", fail_closed=True))],
)
def upload_dataset(
    project_id: UUID,
    user: CurrentUser,
    service: DatasetServiceDep,
    file: Annotated[UploadFile, File()],
    name: Annotated[str | None, Form()] = None,
) -> UploadResponse:
    result = service.upload(
        project_id=project_id,
        user=user,
        filename=file.filename,
        stream=file.file,
        name=name,
    )
    return UploadResponse(
        dataset=DatasetResponse.of(result.dataset),
        version=DatasetVersionResponse(
            version=result.version.version,
            size_bytes=result.version.size_bytes,
            checksum_sha256=result.version.checksum_sha256.hex(),
        ),
        # `hld.md` §4.1's contract, finally honest: the upload transaction
        # enqueued the profiling job, so the dataset really is PROFILING.
        status="PROFILING",
        job_id=result.profile_job.id if result.profile_job else None,
    )


@router.get("/{project_id}/datasets", response_model=list[DatasetResponse])
def list_datasets(
    project_id: UUID, user: CurrentUser, service: DatasetServiceDep
) -> list[DatasetResponse]:
    return [
        DatasetResponse.of(d) for d in service.list_for_project(project_id=project_id, user=user)
    ]


# A second router, not nested under /projects: a dataset already knows which
# project it belongs to, so requiring the caller to repeat it in the path
# would create a second source of truth that could disagree with the first.
versions_router = APIRouter(prefix="/api/v1/datasets", tags=["datasets"])


@versions_router.post(
    "/{dataset_id}/versions",
    # 202 for the same reason as the first upload: a new version is profiled
    # by the same job type, in the same other process.
    status_code=status.HTTP_202_ACCEPTED,
    response_model=UploadResponse,
    dependencies=[Depends(rate_limit(bucket="upload", fail_closed=True))],
)
def upload_dataset_version(
    dataset_id: UUID,
    user: CurrentUser,
    service: DatasetServiceDep,
    file: Annotated[UploadFile, File()],
) -> UploadResponse:
    result = service.upload_version(
        dataset_id=dataset_id, user=user, filename=file.filename, stream=file.file
    )
    return UploadResponse(
        dataset=DatasetResponse.of(result.dataset),
        version=DatasetVersionResponse(
            version=result.version.version,
            size_bytes=result.version.size_bytes,
            checksum_sha256=result.version.checksum_sha256.hex(),
        ),
        status="PROFILING",
        job_id=result.profile_job.id if result.profile_job else None,
    )
