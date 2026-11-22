"""Project use cases, and the one place resource ownership is resolved.

The IDOR defence is structural, not a rule each route is trusted to
remember: every read of a project goes through `get_owned_project`, which
loads the row and checks its owner in the same step. A route physically
cannot obtain a project without that check having happened.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

from app.application.audit import AuditTrail
from app.domain.entities import AuditAction, Project, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.repositories import ProjectRepository, UnitOfWork


class ProjectService:
    def __init__(
        self,
        *,
        projects: ProjectRepository,
        uow: UnitOfWork,
        audit: AuditTrail,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._projects = projects
        self._uow = uow
        self._audit = audit
        self._now = clock or (lambda: datetime.now(UTC))

    def create(self, *, owner: User, name: str, description: str | None) -> Project:
        # owner_id comes from the authenticated identity, never from the
        # request body. A client-supplied owner_id is an authorization bypass
        # with extra steps.
        project = Project(
            id=new_id(),
            owner_id=owner.id,
            name=name,
            description=description,
            # Set here and written explicitly rather than relying on the
            # column default, so the returned entity carries the real value
            # without a read-back round trip. The DB default remains as a
            # safety net for any writer that isn't us.
            created_at=self._now(),
        )
        self._projects.add(project)
        self._uow.commit()
        return project

    def get_owned_project(self, *, project_id: UUID, user: User) -> Project:
        """Load a project the user owns, or raise `NotFoundError`.

        Identical error whether the project does not exist or belongs to
        someone else. A `403` here would confirm the row exists and turn an
        ID probe into an enumeration oracle — threat model §69,
        `test_foreign_resource_returns_404`.
        """
        project = self._projects.get(project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("project not found")
        return project

    def list_for_user(self, *, user: User) -> list[Project]:
        return self._projects.list_for_owner(user.id)

    def update(
        self, *, project_id: UUID, user: User, name: str | None, description: str | None
    ) -> Project:
        """`PATCH` — only the fields sent are touched, and `description`
        cannot be cleared back to null this way (`ProjectRepository.update`).
        """
        self._owned_or_deny(project_id, user, "project.update")
        self._projects.update(project_id, name=name, description=description)
        self._audit.record(
            "project.update",
            resource_type="project",
            actor_user_id=user.id,
            resource_id=project_id,
            details={
                "fields": [
                    field
                    for field, value in (("name", name), ("description", description))
                    if value is not None
                ]
            },
        )
        self._uow.commit()
        updated = self._projects.get(project_id)
        assert updated is not None  # just written, in this same transaction
        return updated

    def delete(self, *, project_id: UUID, user: User) -> None:
        """Soft delete (`ProjectRepository.delete`) — hides the project from
        every read; nothing underneath it is touched or cascaded.

        **Known limitation, stated rather than silently assumed:** an
        investigation already `RUNNING` behind this project keeps running.
        No worker checks `projects.deleted_at`, the same way none checks
        `users.is_active` mid-job — deactivation and deletion both take
        effect on the *next* thing a user does, not on work already in
        flight. Stopping that would need the same cooperative-cancellation
        path `ExecutionReadService.request_cancellation` uses, deliberately
        not wired to this call: deleting a project should not silently
        cancel someone's in-progress experiment.
        """
        self._owned_or_deny(project_id, user, "project.delete")
        self._projects.delete(project_id, deleted_at=self._now())
        self._audit.record(
            "project.delete", resource_type="project", actor_user_id=user.id, resource_id=project_id
        )
        self._uow.commit()

    def _owned_or_deny(self, project_id: UUID, user: User, action: AuditAction) -> Project:
        project = self._projects.get(project_id)
        if project is None or project.owner_id != user.id:
            self._audit.deny(
                action,
                resource_type="project",
                actor_user_id=user.id,
                resource_id=project_id,
                details={"reason": "not_found" if project is None else "foreign"},
            )
            raise NotFoundError("project not found")
        return project
