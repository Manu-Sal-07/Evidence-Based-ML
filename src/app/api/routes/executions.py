"""`GET /api/v1/executions/{id}` and `POST /api/v1/executions/{id}/cancel`.

`01 roadmap.md` 15.5: `request_cancellation()` already existed in the
repository, built in week 8, with no route ever calling it. Both handlers
are wired through `ExecutionReadService`, never `ExecutionService` — see
that class's docstring for why the split is structural, not stylistic.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, status
from pydantic import BaseModel

from app.api.dependencies.auth import CurrentUser, ExecutionReadServiceDep
from app.domain.entities import Execution

router = APIRouter(prefix="/api/v1/executions", tags=["executions"])


class ExecutionResponse(BaseModel):
    id: UUID
    investigation_id: UUID
    plan_version_id: UUID
    status: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error_code: str | None

    @classmethod
    def of(cls, execution: Execution) -> ExecutionResponse:
        return cls(
            id=execution.id,
            investigation_id=execution.investigation_id,
            plan_version_id=execution.plan_version_id,
            status=execution.status,
            created_at=execution.created_at,
            started_at=execution.started_at,
            finished_at=execution.finished_at,
            error_code=execution.error_code,
        )


@router.get("/{execution_id}", response_model=ExecutionResponse)
def get_execution(
    execution_id: UUID, user: CurrentUser, service: ExecutionReadServiceDep
) -> ExecutionResponse:
    return ExecutionResponse.of(service.get_owned_execution(execution_id=execution_id, user=user))


@router.post(
    "/{execution_id}/cancel",
    response_model=ExecutionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        404: {"description": "Execution not found or not owned by the caller"},
        409: {"description": "Execution has already reached a final status"},
    },
)
def cancel_execution(
    execution_id: UUID, user: CurrentUser, service: ExecutionReadServiceDep
) -> ExecutionResponse:
    """`202`, not `200`: this requests a stop, it does not guarantee one.

    A `QUEUED` or between-attempts `RUNNING` job stops. A container already
    training runs to completion or its own timeout — there is no per-node or
    mid-sandbox cancellation check yet (`ExecutionReadService.request_cancellation`).
    """
    return ExecutionResponse.of(service.request_cancellation(execution_id=execution_id, user=user))
