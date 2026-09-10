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

from app.domain.entities import Project, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.repositories import ProjectRepository, UnitOfWork


class ProjectService:
    def __init__(
        self,
        *,
        projects: ProjectRepository,
        uow: UnitOfWork,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._projects = projects
        self._uow = uow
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
