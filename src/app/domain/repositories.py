"""Repository and unit-of-work ports.

`Protocol` rather than ABC: the infrastructure adapters don't inherit from
anything, so nothing in `infrastructure/` needs to import `domain/` merely to
satisfy a base class, and a test double is any object with the right shape.

Only the methods that have a caller today are declared. A port with
speculative methods is an interface nobody has validated.
"""

from __future__ import annotations

from typing import IO, Protocol
from uuid import UUID

from app.domain.entities import (
    Dataset,
    DatasetVersion,
    Project,
    RefreshToken,
    StoredObject,
    User,
)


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


class DatasetRepository(Protocol):
    def add(self, dataset: Dataset) -> None: ...

    def get(self, dataset_id: UUID) -> Dataset | None: ...

    def add_version(self, version: DatasetVersion) -> None: ...

    def next_version_number(self, dataset_id: UUID) -> int:
        """The next dense version number for this dataset.

        Racy by nature — two concurrent uploads can read the same answer.
        The unique index on (dataset_id, version) is what actually decides;
        the loser gets a ConflictError rather than a duplicate version.
        """
        ...

    def list_for_project(self, project_id: UUID) -> list[Dataset]: ...


class ObjectStore(Protocol):
    """Streams bytes into object storage, hashing and counting as it goes."""

    def put_stream(self, *, key: str, stream: IO[bytes], max_bytes: int) -> StoredObject: ...
