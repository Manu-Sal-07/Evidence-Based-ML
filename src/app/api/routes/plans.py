"""Investigations and plan approval.

`hld.md` §4.1 names `POST /api/v1/plans/{id}/approve` verbatim, and the
golden-path acceptance test has been asserting it since week 0. This is the
route that makes the human-in-the-loop step real.

**No route generates plans.** `PlanService.generate_plans` calls an LLM twice
and validates against a full dataset profile — expensive and slow, so it
belongs on the queue (week 8) and is driven by the graph (week 7). The same
rule that kept profiling out of a request keeps planning out of one, and the
dependency wiring reflects it: nothing here can reach a planner.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from fastapi import APIRouter, status
from pydantic import BaseModel, Field

from app.api.dependencies.auth import CurrentUser, PlanServiceDep
from app.domain.entities import Investigation, PlanVersion

router = APIRouter(prefix="/api/v1", tags=["plans"])


class CreateInvestigationRequest(BaseModel):
    """What the caller asks of a dataset version.

    `task_type`, `target` and `time_column` are explicit in week 6. Week 7's
    `understand_problem` node derives them from `user_request` with an LLM —
    and validates them through the same `ProblemSpec` validator this endpoint
    already uses, which is why that contract was built first.
    """

    dataset_version_id: UUID
    user_request: str = Field(min_length=1, max_length=4000)
    task_type: str
    target: str = Field(min_length=1, max_length=512)
    time_column: str | None = Field(default=None, max_length=512)


class InvestigationResponse(BaseModel):
    id: UUID
    project_id: UUID
    dataset_version_id: UUID
    status: str
    problem_spec: dict[str, Any] | None
    created_at: datetime

    @classmethod
    def of(cls, investigation: Investigation) -> InvestigationResponse:
        return cls(
            id=investigation.id,
            project_id=investigation.project_id,
            dataset_version_id=investigation.dataset_version_id,
            status=investigation.status,
            problem_spec=investigation.problem_spec,
            created_at=investigation.created_at,
        )


class PlanVersionResponse(BaseModel):
    id: UUID
    plan_id: UUID
    version: int
    status: str
    created_by: str
    spec: dict[str, Any]
    rationale: str | None
    approved_at: datetime | None

    @classmethod
    def of(cls, version: PlanVersion) -> PlanVersionResponse:
        return cls(
            id=version.id,
            plan_id=version.plan_id,
            version=version.version,
            status=version.status,
            # Exposed so a reviewer can see whether a human or the agent
            # wrote what they are approving. That distinction is the whole
            # point of the column being a closed set.
            created_by=version.created_by,
            spec=version.spec,
            rationale=version.rationale,
            approved_at=version.approved_at,
        )
        # `approved_by` is deliberately not returned: it is a user id, and a
        # plan response is not a place to leak one.


@router.post(
    "/investigations",
    status_code=status.HTTP_201_CREATED,
    response_model=InvestigationResponse,
)
def create_investigation(
    body: CreateInvestigationRequest,
    user: CurrentUser,
    service: PlanServiceDep,
) -> InvestigationResponse:
    investigation = service.create_investigation(
        dataset_version_id=body.dataset_version_id,
        user=user,
        user_request=body.user_request,
        task_type=body.task_type,
        target=body.target,
        time_column=body.time_column,
    )
    return InvestigationResponse.of(investigation)


@router.get("/investigations/{investigation_id}", response_model=InvestigationResponse)
def get_investigation(
    investigation_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> InvestigationResponse:
    return InvestigationResponse.of(
        service.get_owned_investigation(investigation_id=investigation_id, user=user)
    )


@router.get("/investigations/{investigation_id}/plans", response_model=list[PlanVersionResponse])
def list_plan_versions(
    investigation_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> list[PlanVersionResponse]:
    versions = service.list_plan_versions(investigation_id=investigation_id, user=user)
    return [PlanVersionResponse.of(version) for version in versions]


@router.get("/plans/{plan_version_id}", response_model=PlanVersionResponse)
def get_plan_version(
    plan_version_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> PlanVersionResponse:
    return PlanVersionResponse.of(
        service.get_owned_plan_version(plan_version_id=plan_version_id, user=user)
    )


@router.post("/plans/{plan_version_id}/approve", response_model=PlanVersionResponse)
def approve_plan_version(
    plan_version_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> PlanVersionResponse:
    """Approve one plan version.

    The path names a **version**, not a plan. Approving "the plan" would be
    ambiguous the moment a revision exists, and an audit record that cannot
    say exactly what was approved is not an audit record.

    `hld.md` §4.1 specifies `202 Accepted` here, because in the finished
    system approval resumes the graph and schedules execution. Week 6 returns
    **200** with the approved version: there is no job to accept yet, and
    returning 202 for work nothing will do would be a lie the acceptance test
    would have to be written around. It becomes 202 in week 8, when approval
    genuinely enqueues something.
    """
    return PlanVersionResponse.of(service.approve(plan_version_id=plan_version_id, user=user))


@router.post("/plans/{plan_version_id}/reject", response_model=PlanVersionResponse)
def reject_plan_version(
    plan_version_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> PlanVersionResponse:
    return PlanVersionResponse.of(service.reject(plan_version_id=plan_version_id, user=user))
