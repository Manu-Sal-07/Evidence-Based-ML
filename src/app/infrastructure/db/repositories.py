"""Postgres implementations of the domain repository ports.

Every query is parameterised through SQLAlchemy — never string-formatted SQL
(threat model §81). Rows are mapped to domain entities on the way out, so
nothing above this layer ever holds a `Session`-attached object.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast
from uuid import UUID

from sqlalchemy import case, delete, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.domain.entities import (
    Dataset,
    DatasetFinding,
    DatasetProfile,
    DatasetVersion,
    Execution,
    ExecutionStatus,
    Investigation,
    InvestigationStatus,
    Plan,
    PlanAuthor,
    PlanVersion,
    PlanVersionStatus,
    Project,
    RefreshToken,
    Role,
    Severity,
    User,
)
from app.domain.errors import ConflictError
from app.infrastructure.db.models import (
    DatasetFindingRow,
    DatasetProfileRow,
    DatasetRow,
    DatasetVersionRow,
    ExecutionRow,
    InvestigationRow,
    PlanRow,
    PlanVersionRow,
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

    def get_version(self, dataset_version_id: UUID) -> DatasetVersion | None:
        row = self._session.get(DatasetVersionRow, dataset_version_id)
        return _to_dataset_version(row) if row else None

    def list_versions(self, dataset_id: UUID) -> list[DatasetVersion]:
        rows = self._session.scalars(
            select(DatasetVersionRow)
            .where(DatasetVersionRow.dataset_id == dataset_id)
            .order_by(DatasetVersionRow.version.desc())
        ).all()
        return [_to_dataset_version(row) for row in rows]

    def set_version_shape(
        self, dataset_version_id: UUID, *, row_count: int, column_count: int
    ) -> None:
        self._session.execute(
            update(DatasetVersionRow)
            .where(DatasetVersionRow.id == dataset_version_id)
            .values(row_count=row_count, column_count=column_count)
        )


def _to_dataset_version(row: DatasetVersionRow) -> DatasetVersion:
    return DatasetVersion(
        id=row.id,
        dataset_id=row.dataset_id,
        version=row.version,
        storage_uri=row.storage_uri,
        checksum_sha256=row.checksum_sha256,
        size_bytes=row.size_bytes,
        created_by=row.created_by,
        created_at=row.created_at,
    )


class SqlAlchemyProfileRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add_profile(self, profile: DatasetProfile) -> None:
        self._session.add(
            DatasetProfileRow(
                id=profile.id,
                dataset_version_id=profile.dataset_version_id,
                profile=profile.profile,
                profiler_version=profile.profiler_version,
                computed_at=profile.computed_at,
            )
        )

    def get_profile(self, dataset_version_id: UUID) -> DatasetProfile | None:
        row = self._session.scalars(
            select(DatasetProfileRow).where(
                DatasetProfileRow.dataset_version_id == dataset_version_id
            )
        ).first()
        if row is None:
            return None
        return DatasetProfile(
            id=row.id,
            dataset_version_id=row.dataset_version_id,
            profile=row.profile,
            profiler_version=row.profiler_version,
            computed_at=row.computed_at,
        )

    def add_findings(self, findings: list[DatasetFinding]) -> None:
        self._session.add_all(
            DatasetFindingRow(
                id=finding.id,
                dataset_version_id=finding.dataset_version_id,
                code=finding.code,
                severity=finding.severity,
                column_name=finding.column_name,
                # float -> Decimal at the boundary, because the column is
                # NUMERIC(3,2). Going through `str` rather than
                # `Decimal(float)` avoids inheriting the binary-float
                # approximation the NUMERIC column exists to escape.
                confidence=(
                    None if finding.confidence is None else Decimal(str(finding.confidence))
                ),
                detail=finding.detail,
                detector=finding.detector,
                detector_version=finding.detector_version,
                created_at=finding.created_at,
            )
            for finding in findings
        )

    def list_findings(self, dataset_version_id: UUID) -> list[DatasetFinding]:
        rows = self._session.scalars(
            select(DatasetFindingRow)
            .where(DatasetFindingRow.dataset_version_id == dataset_version_id)
            # Severity first so the panel's "criticals at the top" ordering
            # comes from the query, not from sorting in Python after the
            # fact. A CASE expression rather than alphabetical, because
            # 'critical' < 'info' < 'warning' alphabetically is the wrong
            # order and would be an easy silent bug.
            .order_by(
                case(
                    {"critical": 0, "warning": 1, "info": 2},
                    value=DatasetFindingRow.severity,
                    else_=3,
                ),
                DatasetFindingRow.code,
                DatasetFindingRow.column_name,
            )
        ).all()
        return [
            DatasetFinding(
                id=row.id,
                dataset_version_id=row.dataset_version_id,
                code=row.code,
                severity=cast(Severity, row.severity),
                column_name=row.column_name,
                confidence=None if row.confidence is None else float(row.confidence),
                detail=row.detail,
                detector=row.detector,
                detector_version=row.detector_version,
                created_at=row.created_at,
            )
            for row in rows
        ]

    def delete_findings(self, dataset_version_id: UUID, *, detector: str) -> None:
        self._session.execute(
            delete(DatasetFindingRow).where(
                DatasetFindingRow.dataset_version_id == dataset_version_id,
                DatasetFindingRow.detector == detector,
            )
        )


def _to_investigation(row: InvestigationRow) -> Investigation:
    return Investigation(
        id=row.id,
        project_id=row.project_id,
        dataset_version_id=row.dataset_version_id,
        user_request=row.user_request,
        status=cast(InvestigationStatus, row.status),
        problem_spec=row.problem_spec,
        created_by=row.created_by,
        created_at=row.created_at,
        revision_count=row.revision_count,
        thread_id=row.thread_id,
    )


class SqlAlchemyInvestigationRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, investigation: Investigation) -> None:
        self._session.add(
            InvestigationRow(
                id=investigation.id,
                project_id=investigation.project_id,
                dataset_version_id=investigation.dataset_version_id,
                user_request=investigation.user_request,
                problem_spec=investigation.problem_spec,
                status=investigation.status,
                revision_count=investigation.revision_count,
                thread_id=investigation.thread_id,
                created_by=investigation.created_by,
                created_at=investigation.created_at,
            )
        )

    def get(self, investigation_id: UUID) -> Investigation | None:
        row = self._session.get(InvestigationRow, investigation_id)
        return _to_investigation(row) if row else None

    def list_for_project(self, project_id: UUID) -> list[Investigation]:
        rows = self._session.scalars(
            select(InvestigationRow)
            .where(InvestigationRow.project_id == project_id)
            .order_by(InvestigationRow.created_at.desc())
        ).all()
        return [_to_investigation(row) for row in rows]

    def set_problem_spec(self, investigation_id: UUID, spec: dict[str, Any]) -> None:
        self._session.execute(
            update(InvestigationRow)
            .where(InvestigationRow.id == investigation_id)
            .values(problem_spec=spec)
        )

    def set_status(self, investigation_id: UUID, status: str) -> None:
        self._session.execute(
            update(InvestigationRow)
            .where(InvestigationRow.id == investigation_id)
            .values(status=status)
        )


def _to_plan(row: PlanRow) -> Plan:
    return Plan(id=row.id, investigation_id=row.investigation_id, created_at=row.created_at)


def _to_plan_version(row: PlanVersionRow) -> PlanVersion:
    return PlanVersion(
        id=row.id,
        plan_id=row.plan_id,
        version=row.version,
        spec=row.spec,
        status=cast(PlanVersionStatus, row.status),
        created_by=cast(PlanAuthor, row.created_by),
        created_at=row.created_at,
        rationale=row.rationale,
        approved_by=row.approved_by,
        approved_at=row.approved_at,
    )


class SqlAlchemyPlanRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add_plan(self, plan: Plan) -> None:
        self._session.add(
            PlanRow(
                id=plan.id,
                investigation_id=plan.investigation_id,
                created_at=plan.created_at,
            )
        )

    def get_plan(self, plan_id: UUID) -> Plan | None:
        row = self._session.get(PlanRow, plan_id)
        return _to_plan(row) if row else None

    def list_plans(self, investigation_id: UUID) -> list[Plan]:
        rows = self._session.scalars(
            select(PlanRow)
            .where(PlanRow.investigation_id == investigation_id)
            .order_by(PlanRow.created_at)
        ).all()
        return [_to_plan(row) for row in rows]

    def add_version(self, version: PlanVersion) -> None:
        self._session.add(
            PlanVersionRow(
                id=version.id,
                plan_id=version.plan_id,
                version=version.version,
                spec=version.spec,
                rationale=version.rationale,
                status=version.status,
                created_by=version.created_by,
                approved_by=version.approved_by,
                approved_at=version.approved_at,
                created_at=version.created_at,
            )
        )

    def get_version(self, plan_version_id: UUID) -> PlanVersion | None:
        row = self._session.get(PlanVersionRow, plan_version_id)
        return _to_plan_version(row) if row else None

    def list_versions(self, plan_id: UUID) -> list[PlanVersion]:
        rows = self._session.scalars(
            select(PlanVersionRow)
            .where(PlanVersionRow.plan_id == plan_id)
            .order_by(PlanVersionRow.version)
        ).all()
        return [_to_plan_version(row) for row in rows]

    def next_version_number(self, plan_id: UUID) -> int:
        highest = self._session.scalars(
            select(func.max(PlanVersionRow.version)).where(PlanVersionRow.plan_id == plan_id)
        ).first()
        return (highest or 0) + 1

    def approve(self, plan_version_id: UUID, *, approved_by: UUID, approved_at: datetime) -> None:
        # Status, approver and timestamp in one statement. Writing them
        # separately would pass through a state the CHECK constraint forbids,
        # so the constraint is what forces this to be atomic.
        self._session.execute(
            update(PlanVersionRow)
            .where(PlanVersionRow.id == plan_version_id)
            .values(status="APPROVED", approved_by=approved_by, approved_at=approved_at)
        )

    def reject(self, plan_version_id: UUID) -> None:
        self._session.execute(
            update(PlanVersionRow)
            .where(PlanVersionRow.id == plan_version_id)
            .values(status="REJECTED")
        )

    def supersede_approved(self, plan_id: UUID) -> None:
        self._session.execute(
            update(PlanVersionRow)
            .where(PlanVersionRow.plan_id == plan_id, PlanVersionRow.status == "APPROVED")
            .values(status="SUPERSEDED")
        )


def _to_execution(row: ExecutionRow) -> Execution:
    return Execution(
        id=row.id,
        investigation_id=row.investigation_id,
        plan_version_id=row.plan_version_id,
        project_id=row.project_id,
        status=cast(ExecutionStatus, row.status),
        idempotency_key=row.idempotency_key,
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
        error_code=row.error_code,
    )


class SqlAlchemyExecutionRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, execution: Execution) -> None:
        self._session.add(
            ExecutionRow(
                id=execution.id,
                investigation_id=execution.investigation_id,
                plan_version_id=execution.plan_version_id,
                project_id=execution.project_id,
                status=execution.status,
                idempotency_key=execution.idempotency_key,
                created_at=execution.created_at,
            )
        )

    def get(self, execution_id: UUID) -> Execution | None:
        row = self._session.get(ExecutionRow, execution_id)
        return _to_execution(row) if row else None

    def get_by_idempotency_key(self, key: str) -> Execution | None:
        row = self._session.scalars(
            select(ExecutionRow).where(ExecutionRow.idempotency_key == key)
        ).first()
        return _to_execution(row) if row else None

    def mark_running(self, execution_id: UUID, *, started_at: datetime) -> None:
        # `started_at` is only set if it is not already set, so a redelivered
        # job resuming the same execution does not rewrite when the work
        # actually began. Idempotent by construction rather than by the caller
        # remembering to check first.
        self._session.execute(
            update(ExecutionRow)
            .where(ExecutionRow.id == execution_id)
            .values(
                status="RUNNING",
                started_at=func.coalesce(ExecutionRow.started_at, started_at),
            )
        )

    def list_for_investigation(self, investigation_id: UUID) -> list[Execution]:
        rows = self._session.scalars(
            select(ExecutionRow)
            .where(ExecutionRow.investigation_id == investigation_id)
            .order_by(ExecutionRow.created_at)
        ).all()
        return [_to_execution(row) for row in rows]
