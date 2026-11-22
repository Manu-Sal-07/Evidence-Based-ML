"""Project endpoints — the first resources guarded by ownership.

Every handler takes `CurrentUser` and passes it to the service. There is no
code path that reads a project without `get_owned_project` having resolved
ownership first.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, status
from pydantic import BaseModel, Field, model_validator

from app.api.dependencies.auth import CurrentUser, ProjectServiceDep
from app.domain.entities import Project

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


class CreateProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    # Note what is absent: no owner_id. Ownership comes from the
    # authenticated identity, never from the body — accepting it here would
    # be an authorization bypass dressed as a field.


class ProjectResponse(BaseModel):
    id: UUID
    name: str
    description: str | None
    created_at: datetime

    @classmethod
    def of(cls, project: Project) -> ProjectResponse:
        return cls(
            id=project.id,
            name=project.name,
            description=project.description,
            created_at=project.created_at,
        )


@router.post("", status_code=status.HTTP_201_CREATED, response_model=ProjectResponse)
def create_project(
    payload: CreateProjectRequest, user: CurrentUser, service: ProjectServiceDep
) -> ProjectResponse:
    project = service.create(owner=user, name=payload.name, description=payload.description)
    return ProjectResponse.of(project)


@router.get("", response_model=list[ProjectResponse])
def list_projects(user: CurrentUser, service: ProjectServiceDep) -> list[ProjectResponse]:
    return [ProjectResponse.of(p) for p in service.list_for_user(user=user)]


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: UUID, user: CurrentUser, service: ProjectServiceDep) -> ProjectResponse:
    # Raises NotFoundError — identical whether the project is missing or
    # belongs to someone else.
    return ProjectResponse.of(service.get_owned_project(project_id=project_id, user=user))


class UpdateProjectRequest(BaseModel):
    """Both fields optional (a `PATCH`), but `exclude_unset` is what actually
    decides which are touched — `name=None` sent on the wire is indistinguishable
    from `name` omitted, once Pydantic has parsed it, so a caller cannot use
    this DTO to clear a field. `description` can be overwritten with a new
    string but not cleared back to null in v1 — `ProjectRepository.update`."""

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def _at_least_one_field(self) -> UpdateProjectRequest:
        if self.name is None and self.description is None:
            raise ValueError("at least one of name or description must be provided")
        return self


@router.patch("/{project_id}", response_model=ProjectResponse)
def update_project(
    project_id: UUID,
    payload: UpdateProjectRequest,
    user: CurrentUser,
    service: ProjectServiceDep,
) -> ProjectResponse:
    updated = service.update(
        project_id=project_id, user=user, name=payload.name, description=payload.description
    )
    return ProjectResponse.of(updated)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: UUID, user: CurrentUser, service: ProjectServiceDep) -> None:
    """Soft delete — `projects.deleted_at`, nothing cascades
    (`ProjectRepository.delete`). Hides the project from every list and read;
    does not stop an investigation already running behind it."""
    service.delete(project_id=project_id, user=user)
