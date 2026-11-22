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
    #: The job accepted alongside this resource. Present on the 202 responses,
    #: absent on a plain GET — a read is not an acceptance of anything.
    job_id: UUID | None = None

    @classmethod
    def of(
        cls, investigation: Investigation, *, job_id: UUID | None = None
    ) -> InvestigationResponse:
        return cls(
            id=investigation.id,
            project_id=investigation.project_id,
            dataset_version_id=investigation.dataset_version_id,
            status=investigation.status,
            problem_spec=investigation.problem_spec,
            created_at=investigation.created_at,
            job_id=job_id,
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
    #: The resume job the approval enqueued. Only ever set on the 202.
    job_id: UUID | None = None

    @classmethod
    def of(cls, version: PlanVersion, *, job_id: UUID | None = None) -> PlanVersionResponse:
        return cls(
            job_id=job_id,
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
    # 202: the investigation row exists, but the thing the caller actually
    # wants — plans to approve — is produced by a graph run enqueued in the
    # same transaction and executed in the worker. Returning 201 would claim
    # the resource is finished when its interesting half has not started.
    status_code=status.HTTP_202_ACCEPTED,
    response_model=InvestigationResponse,
)
def create_investigation(
    body: CreateInvestigationRequest,
    user: CurrentUser,
    service: PlanServiceDep,
) -> InvestigationResponse:
    created = service.create_investigation(
        dataset_version_id=body.dataset_version_id,
        user=user,
        user_request=body.user_request,
        task_type=body.task_type,
        target=body.target,
        time_column=body.time_column,
    )
    return InvestigationResponse.of(created.investigation, job_id=created.job.id)


@router.get("/projects/{project_id}/investigations", response_model=list[InvestigationResponse])
def list_investigations(
    project_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> list[InvestigationResponse]:
    investigations = service.list_for_project(project_id=project_id, user=user)
    return [InvestigationResponse.of(inv) for inv in investigations]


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


@router.post(
    "/plans/{plan_version_id}/approve",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=PlanVersionResponse,
)
def approve_plan_version(
    plan_version_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> PlanVersionResponse:
    """Approve one plan version.

    The path names a **version**, not a plan. Approving "the plan" would be
    ambiguous the moment a revision exists, and an audit record that cannot
    say exactly what was approved is not an audit record.

    **202 at last** — `hld.md` §4.1 specified it in week 0 and week 6 returned
    200 deliberately, because there was no job to accept and returning 202 for
    work nothing would do is a lie the acceptance test would have had to be
    written around. Now the approval transaction really does enqueue a
    `resume_investigation` job, so 202 is the accurate answer: the decision is
    recorded and durable, and the execution it triggers happens in the worker.
    """
    result = service.approve(plan_version_id=plan_version_id, user=user)
    return PlanVersionResponse.of(result.version, job_id=result.job.id if result.job else None)


@router.post("/plans/{plan_version_id}/reject", response_model=PlanVersionResponse)
def reject_plan_version(
    plan_version_id: UUID, user: CurrentUser, service: PlanServiceDep
) -> PlanVersionResponse:
    return PlanVersionResponse.of(service.reject(plan_version_id=plan_version_id, user=user))


class PlanRevisionRequest(BaseModel):
    """`01 roadmap.md` §4's Engineer Override: a human redirecting a plan
    before ever approving it, rather than only Approve or Reject.

    Both fields are free text and travel to the LLM as fenced, labelled
    untrusted data — the same treatment dataset column names get — because a
    user asking for a change is not an authority any more than a CSV header
    is (`agents/planner.py::_revision_user_prompt`).
    """

    requested_change: str = Field(min_length=1, max_length=2000)
    reason: str = Field(min_length=1, max_length=2000)


class PlanRevisionAcceptedResponse(BaseModel):
    plan_version_id: UUID
    job_id: UUID


@router.post(
    "/plans/{plan_version_id}/revise",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=PlanRevisionAcceptedResponse,
)
def revise_plan_version(
    plan_version_id: UUID,
    body: PlanRevisionRequest,
    user: CurrentUser,
    service: PlanServiceDep,
) -> PlanRevisionAcceptedResponse:
    """Ask for a different plan. **202, not 200 or 201** — same reasoning as
    `create_investigation`: this call calls no LLM itself (`CLAUDE.md` §6),
    it enqueues a `revise_plan` job and returns immediately. The revised
    version — v2 of the same plan, `PROPOSED` — appears once the worker has
    run it; poll `GET /investigations/{id}/plans`.

    Only a `PROPOSED`, non-baseline version can be targeted — a `ConflictError`
    (409) covers the wrong status or an exhausted revision budget, and an
    `InvalidInputError` (422) covers an attempt to revise the baseline. Every
    gate that applies to the planner's own proposals — the leakage check
    above all — applies identically to a human-requested one; that is checked
    once the job runs, not here, because it needs the dataset profile and an
    LLM call to evaluate.
    """
    job = service.request_revision(
        plan_version_id=plan_version_id,
        user=user,
        requested_change=body.requested_change,
        reason=body.reason,
    )
    return PlanRevisionAcceptedResponse(plan_version_id=plan_version_id, job_id=job.id)
