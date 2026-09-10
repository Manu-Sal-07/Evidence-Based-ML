"""Repository and unit-of-work ports.

`Protocol` rather than ABC: the infrastructure adapters don't inherit from
anything, so nothing in `infrastructure/` needs to import `domain/` merely to
satisfy a base class, and a test double is any object with the right shape.

Only the methods that have a caller today are declared. A port with
speculative methods is an interface nobody has validated.
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from app.domain.entities import Project, RefreshToken, User


class UnitOfWork(Protocol):
    """Explicit transaction control for the application layer.

    Exists because of one concrete requirement: when refresh-token reuse is
    detected, the family revocation must be *committed* and the request must
    still fail. If the API edge simply rolled back on exception, the attacker
    would trip the alarm and undo it in the same breath.
    """

    def commit(self) -> None: ...

    def rollback(self) -> None: ...


class UserRepository(Protocol):
    def add(self, user: User) -> None: ...

    def get_by_id(self, user_id: UUID) -> User | None: ...

    def get_by_email(self, email: str) -> User | None: ...


class RefreshTokenRepository(Protocol):
    def add(self, token: RefreshToken) -> None: ...

    def get_by_hash(self, token_hash: bytes) -> RefreshToken | None: ...

    def mark_used(self, token_id: UUID, *, replaced_by: UUID | None) -> None: ...

    def revoke_family(self, family_id: UUID) -> None:
        """Revoke every not-yet-revoked token in the family."""
        ...


class ProjectRepository(Protocol):
    def add(self, project: Project) -> None: ...

    def get(self, project_id: UUID) -> Project | None: ...

    def list_for_owner(self, owner_id: UUID) -> list[Project]: ...
