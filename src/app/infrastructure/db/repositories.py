"""Postgres implementations of the domain repository ports.

Every query is parameterised through SQLAlchemy — never string-formatted SQL
(threat model §81). Rows are mapped to domain entities on the way out, so
nothing above this layer ever holds a `Session`-attached object.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import cast
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.domain.entities import Dataset, DatasetVersion, Project, RefreshToken, Role, User
from app.domain.errors import ConflictError
from app.infrastructure.db.models import (
    DatasetRow,
    DatasetVersionRow,
    ProjectRow,
    RefreshTokenRow,
    UserRow,
)


class SqlAlchemyUnitOfWork:
    def __init__(self, session: Session) -> None:
        self._session = session

    def commit(self) -> None:
        """Translate constraint violations into domain errors.

        This is where a unique index actually fires, so this is where it gets
        turned into a `ConflictError`. Checking for an existing row first and
        then inserting would be a TOCTOU race that two concurrent requests
        will lose — the database is the arbiter.
        """
        try:
            self._session.commit()
        except IntegrityError as exc:
            self._session.rollback()
            detail = str(exc.orig)
            if "users_email_lower_uq" in detail:
                raise ConflictError("email is already registered") from exc
            if "dataset_versions_dataset_version_uq" in detail:
                # Two uploads raced for the same version number. The loser
                # learns it here, from the database, rather than from a
                # check that would have been stale by the time it ran.
                raise ConflictError(
                    "another version was created concurrently; retry the upload"
                ) from exc
            raise ConflictError("the request conflicts with existing data") from exc

    def rollback(self) -> None:
        self._session.rollback()


def _to_user(row: UserRow) -> User:
    return User(
        id=row.id,
        email=row.email,
        password_hash=row.password_hash,
        role=cast(Role, row.role),
        is_active=row.is_active,
    )


class SqlAlchemyUserRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, user: User) -> None:
        self._session.add(
            UserRow(
                id=user.id,
                email=user.email,
                password_hash=user.password_hash,
                role=user.role,
                is_active=user.is_active,
            )
        )

    def get_by_id(self, user_id: UUID) -> User | None:
        row = self._session.get(UserRow, user_id)
        return _to_user(row) if row else None

    def get_by_email(self, email: str) -> User | None:
        # lower(email) matches the functional unique index exactly, so this
        # is an index scan rather than a sequential one.
        row = self._session.scalars(
            select(UserRow).where(func.lower(UserRow.email) == email.lower())
        ).first()
        return _to_user(row) if row else None


class SqlAlchemyRefreshTokenRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, token: RefreshToken) -> None:
        self._session.add(
            RefreshTokenRow(
                id=token.id,
                user_id=token.user_id,
                family_id=token.family_id,
                token_hash=token.token_hash,
                expires_at=token.expires_at,
                used_at=token.used_at,
                revoked_at=token.revoked_at,
            )
        )

    def get_by_hash(self, token_hash: bytes) -> RefreshToken | None:
        row = self._session.scalars(
            select(RefreshTokenRow).where(RefreshTokenRow.token_hash == token_hash)
        ).first()
        if row is None:
            return None
        return RefreshToken(
            id=row.id,
            user_id=row.user_id,
            family_id=row.family_id,
            token_hash=row.token_hash,
            expires_at=row.expires_at,
            used_at=row.used_at,
            revoked_at=row.revoked_at,
        )

    def mark_used(self, token_id: UUID, *, replaced_by: UUID | None) -> None:
        self._session.execute(
            update(RefreshTokenRow)
            .where(RefreshTokenRow.id == token_id)
            .values(used_at=datetime.now(UTC), replaced_by=replaced_by)
        )

    def revoke_family(self, family_id: UUID) -> None:
        self._session.execute(
            update(RefreshTokenRow)
            .where(
                RefreshTokenRow.family_id == family_id,
                RefreshTokenRow.revoked_at.is_(None),
            )
            .values(revoked_at=datetime.now(UTC))
        )


def _to_project(row: ProjectRow) -> Project:
    return Project(
        id=row.id,
        owner_id=row.owner_id,
        name=row.name,
        description=row.description,
        created_at=row.created_at,
    )


class SqlAlchemyProjectRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, project: Project) -> None:
        self._session.add(
            ProjectRow(
                id=project.id,
                owner_id=project.owner_id,
                name=project.name,
                description=project.description,
                created_at=project.created_at,
            )
        )

    def get(self, project_id: UUID) -> Project | None:
        # Soft-deleted rows do not exist as far as any caller is concerned.
        row = self._session.scalars(
            select(ProjectRow).where(ProjectRow.id == project_id, ProjectRow.deleted_at.is_(None))
        ).first()
        return _to_project(row) if row else None

    def list_for_owner(self, owner_id: UUID) -> list[Project]:
        rows = self._session.scalars(
            select(ProjectRow)
            .where(ProjectRow.owner_id == owner_id, ProjectRow.deleted_at.is_(None))
            .order_by(ProjectRow.created_at.desc())
        ).all()
        return [_to_project(row) for row in rows]


def _to_dataset(row: DatasetRow) -> Dataset:
    return Dataset(
        id=row.id,
        project_id=row.project_id,
        name=row.name,
        created_at=row.created_at,
    )


class SqlAlchemyDatasetRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, dataset: Dataset) -> None:
        self._session.add(
            DatasetRow(
                id=dataset.id,
                project_id=dataset.project_id,
                name=dataset.name,
                created_at=dataset.created_at,
            )
        )

    def get(self, dataset_id: UUID) -> Dataset | None:
        row = self._session.scalars(
            select(DatasetRow).where(DatasetRow.id == dataset_id, DatasetRow.deleted_at.is_(None))
        ).first()
        return _to_dataset(row) if row else None

    def add_version(self, version: DatasetVersion) -> None:
        self._session.add(
            DatasetVersionRow(
                id=version.id,
                dataset_id=version.dataset_id,
                version=version.version,
                storage_uri=version.storage_uri,
                checksum_sha256=version.checksum_sha256,
                size_bytes=version.size_bytes,
                created_by=version.created_by,
                created_at=version.created_at,
            )
        )

    def next_version_number(self, dataset_id: UUID) -> int:
        highest = self._session.scalars(
            select(func.max(DatasetVersionRow.version)).where(
                DatasetVersionRow.dataset_id == dataset_id
            )
        ).first()
        return (highest or 0) + 1

    def list_for_project(self, project_id: UUID) -> list[Dataset]:
        rows = self._session.scalars(
            select(DatasetRow)
            .where(DatasetRow.project_id == project_id, DatasetRow.deleted_at.is_(None))
            .order_by(DatasetRow.created_at.desc())
        ).all()
        return [_to_dataset(row) for row in rows]
