"""Postgres implementations of the domain repository ports.

Every query is parameterised through SQLAlchemy — never string-formatted SQL
(threat model §81). Rows are mapped to domain entities on the way out, so
nothing above this layer ever holds a `Session`-attached object.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, cast
from uuid import UUID

from sqlalchemy import case, delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import CursorResult, Result, RowMapping
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.domain.entities import (
    AgentRun,
    AuditEntry,
    Claim,
    ClaimAuthor,
    ClaimEvidence,
    ClaimStatus,
    Dataset,
    DatasetFinding,
    DatasetProfile,
    DatasetVersion,
    Decision,
    Evidence,
    Execution,
    ExecutionStatus,
    Experiment,
    ExperimentKind,
    ExperimentRun,
    ExperimentRunStatus,
    Investigation,
    InvestigationStatus,
    Metric,
    Plan,
    PlanAuthor,
    PlanVersion,
    PlanVersionStatus,
    Project,
    RefreshToken,
    Role,
    Severity,
    SkepticReport,
    User,
)
from app.domain.errors import ConflictError
from app.domain.jobs import Job, JobStatus, LeaseState
from app.infrastructure.db.models import (
    AgentRunRow,
    AuditLogRow,
    ClaimEvidenceRow,
    ClaimRow,
    DatasetFindingRow,
    DatasetProfileRow,
    DatasetRow,
    DatasetVersionRow,
    DecisionRow,
    EvidenceRow,
    ExecutionRow,
    ExperimentRow,
    ExperimentRunRow,
    InvestigationRow,
    JobRow,
    MetricRow,
    PlanRow,
    PlanVersionRow,
    ProjectRow,
    RefreshTokenRow,
    SkepticReportRow,
    UserRow,
)

# Enough to identify a failure, short enough that a job retried three times a
# minute cannot fill a disk with somebody else's stack trace.
_MAX_JOB_ERROR_CHARS = 2000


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

    def update(
        self, project_id: UUID, *, name: str | None = None, description: str | None = None
    ) -> None:
        values: dict[str, Any] = {}
        if name is not None:
            values["name"] = name
        if description is not None:
            values["description"] = description
        if not values:
            return
        self._session.execute(
            update(ProjectRow).where(ProjectRow.id == project_id).values(**values)
        )

    def delete(self, project_id: UUID, *, deleted_at: datetime) -> None:
        self._session.execute(
            update(ProjectRow).where(ProjectRow.id == project_id).values(deleted_at=deleted_at)
        )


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
        # Oldest first — this method was dead code until week 12 gave it a
        # route, and `PlanVersionRepository.list_versions` (below) is the
        # only other version-history read in the codebase; ascending is its
        # precedent, so this matches rather than introducing a second
        # convention for the same shape of query.
        rows = self._session.scalars(
            select(DatasetVersionRow)
            .where(DatasetVersionRow.dataset_id == dataset_id)
            .order_by(DatasetVersionRow.version)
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
        """Insert the profile, flushing so the conflict surfaces here.

        The explicit `flush` is the point. Without it the INSERT is pending
        until *something* triggers a flush — and in `_persist` that something
        was the next statement's autoflush, which raised a raw SQLAlchemy
        `IntegrityError` from a line that looked like an unrelated UPDATE,
        several frames from the write that actually conflicted. Worse, it
        escaped as an infrastructure exception rather than the `ConflictError`
        the `UnitOfWork` port promises, because that conversion only happens
        on `commit()`.

        Flushing here makes the conflict deterministic, attributable to this
        write, and typed — which is what lets the caller treat "another worker
        already profiled this version" as the success it is. Still one
        transaction: a later rollback undoes this flush like any other write.
        """
        self._session.add(
            DatasetProfileRow(
                id=profile.id,
                dataset_version_id=profile.dataset_version_id,
                profile=profile.profile,
                profiler_version=profile.profiler_version,
                computed_at=profile.computed_at,
            )
        )
        try:
            self._session.flush()
        except IntegrityError as exc:
            if "dataset_profiles_version_uniq" not in str(exc.orig):
                raise
            raise ConflictError("this dataset version has already been profiled") from exc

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
        human_revision_count=row.human_revision_count,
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
                human_revision_count=investigation.human_revision_count,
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

    def increment_revision_count(self, investigation_id: UUID) -> int:
        result = self._session.execute(
            update(InvestigationRow)
            .where(InvestigationRow.id == investigation_id)
            .values(revision_count=InvestigationRow.revision_count + 1)
            .returning(InvestigationRow.revision_count)
        )
        return result.scalar_one()

    def increment_human_revision_count(self, investigation_id: UUID) -> int:
        result = self._session.execute(
            update(InvestigationRow)
            .where(InvestigationRow.id == investigation_id)
            .values(human_revision_count=InvestigationRow.human_revision_count + 1)
            .returning(InvestigationRow.human_revision_count)
        )
        return result.scalar_one()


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

    def supersede_version(self, plan_version_id: UUID) -> None:
        self._session.execute(
            update(PlanVersionRow)
            .where(PlanVersionRow.id == plan_version_id, PlanVersionRow.status == "PROPOSED")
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

    def mark_finished(
        self,
        execution_id: UUID,
        *,
        status: str,
        finished_at: datetime,
        error_code: str | None = None,
        error_detail: dict[str, Any] | None = None,
    ) -> None:
        # `finished_at` uses coalesce for the same reason `started_at` does:
        # a redelivered job re-entering this path must not rewrite when the
        # work actually ended.
        self._session.execute(
            update(ExecutionRow)
            .where(ExecutionRow.id == execution_id)
            .values(
                status=status,
                finished_at=func.coalesce(ExecutionRow.finished_at, finished_at),
                error_code=error_code,
                error_detail=error_detail,
            )
        )

    def list_for_investigation(self, investigation_id: UUID) -> list[Execution]:
        rows = self._session.scalars(
            select(ExecutionRow)
            .where(ExecutionRow.investigation_id == investigation_id)
            .order_by(ExecutionRow.created_at)
        ).all()
        return [_to_execution(row) for row in rows]

    def mark_cancel_requested(self, execution_id: UUID) -> bool:
        result = self._session.execute(
            update(ExecutionRow)
            .where(
                ExecutionRow.id == execution_id,
                ExecutionRow.status.not_in(("COMPLETED", "FAILED", "CANCELLED")),
            )
            .values(status="CANCEL_REQUESTED")
        )
        return cast(CursorResult[Any], result).rowcount > 0


def _to_job(row: JobRow) -> Job:
    return Job(
        id=row.id,
        type=row.type,
        payload=dict(row.payload),
        status=cast(JobStatus, row.status),
        idempotency_key=row.idempotency_key,
        created_at=row.created_at,
        priority=row.priority,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        run_after=row.run_after,
        lease_expires_at=row.lease_expires_at,
        locked_by=row.locked_by,
        last_error=row.last_error,
        updated_at=row.updated_at,
    )


def _rows_affected(result: Result[Any]) -> int:
    """How many rows an UPDATE touched.

    `rowcount` is a DBAPI cursor attribute, so it exists only on
    `CursorResult` — `Session.execute` is typed as returning the more general
    `Result`, which is why this needs a cast rather than a plain attribute
    read. Worth a named helper: several queue methods report "did this
    transition actually happen?" and the answer is always this number.
    """
    return cast("CursorResult[Any]", result).rowcount


def _job_from_mapping(row: RowMapping) -> Job:
    """Build a `Job` from a raw `RETURNING *` row.

    The claim and enqueue statements are raw SQL, so what comes back is a
    mapping rather than a `JobRow`. Mapped here rather than re-fetching
    through the ORM: a second SELECT after the UPDATE would be a round trip to
    read a row the database just handed us.
    """
    return Job(
        id=row["id"],
        type=row["type"],
        payload=dict(row["payload"]),
        status=cast(JobStatus, row["status"]),
        idempotency_key=row["idempotency_key"],
        created_at=row["created_at"],
        priority=row["priority"],
        attempts=row["attempts"],
        max_attempts=row["max_attempts"],
        run_after=row["run_after"],
        lease_expires_at=row["lease_expires_at"],
        locked_by=row["locked_by"],
        last_error=row["last_error"],
        updated_at=row["updated_at"],
    )


class SqlAlchemyJobRepository:
    """The queue (ADR-004).

    Written as raw `text()` SQL rather than through the ORM, which is a
    departure from every other repository here and is worth the exception. The
    claim is a CTE containing `FOR UPDATE SKIP LOCKED` feeding an `UPDATE ...
    RETURNING`, and that shape *is* the design. Expressing it through a query
    builder would hide the one query in this codebase most worth reading.

    Every method below is a single statement. That is not stylistic: two
    statements means a window between them, and every classic queue bug lives
    in such a window.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    # --- producing ------------------------------------------------------------

    def enqueue(self, job: Job) -> Job:
        """Insert, or return the live job that already holds this key.

        `ON CONFLICT DO NOTHING` rather than catching `IntegrityError`, and the
        difference matters more here than anywhere else in this codebase.

        This runs **inside the caller's transaction** -- it is the third write
        of the approval transaction (`hld.md` 4.4), alongside the plan and the
        execution. In Postgres a constraint violation aborts the *entire*
        transaction: every later statement fails with "current transaction is
        aborted", and the approval could not be salvaged even by catching the
        exception. There is no `except IntegrityError: pass` that works here
        without a SAVEPOINT. `ON CONFLICT DO NOTHING` never raises, so a
        duplicate enqueue is a no-op the surrounding transaction survives.

        When nothing was inserted the existing live job is returned, so the
        caller gets an id either way and never has to care which happened.
        """
        row = (
            self._session.execute(
                text(
                    """
                    INSERT INTO jobs (
                        id, type, payload, status, priority, attempts, max_attempts,
                        idempotency_key, run_after
                    )
                    VALUES (
                        :id, :type, CAST(:payload AS JSONB), 'QUEUED', :priority, 0,
                        :max_attempts, :idempotency_key, COALESCE(:run_after, now())
                    )
                    ON CONFLICT (idempotency_key)
                        WHERE status IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED')
                        DO NOTHING
                    RETURNING *
                    """
                ),
                {
                    "id": job.id,
                    "type": job.type,
                    "payload": json.dumps(dict(job.payload)),
                    "priority": job.priority,
                    "max_attempts": job.max_attempts,
                    "idempotency_key": job.idempotency_key,
                    "run_after": job.run_after,
                },
            )
            .mappings()
            .first()
        )
        if row is not None:
            return _job_from_mapping(row)

        existing = self.get_by_idempotency_key(job.idempotency_key)
        if existing is None:  # pragma: no cover - only if the row vanished mid-statement
            raise ConflictError("a job with this idempotency key already exists")
        return existing

    # --- consuming ------------------------------------------------------------

    def claim(
        self, *, worker_id: str, lease_seconds: int, types: Sequence[str], now: datetime
    ) -> Job | None:
        """Take the next runnable job. One statement, so there is no window.

        Four things to be able to explain about this query, because all four
        get asked:

        1. **`FOR UPDATE SKIP LOCKED`.** Without `SKIP LOCKED`, ten workers
           running this serialise behind one row lock: each waits for the row
           the first took, then re-evaluates and finds it no longer QUEUED.
           Concurrency of one. With it, a worker steps over rows another
           transaction holds and takes the next available one. That single
           keyword is the whole mechanism.
        2. **`LIMIT 1` inside the CTE, not outside.** The lock is taken by the
           inner SELECT. Limiting afterwards would lock every candidate row and
           discard all but one -- holding locks this worker never intends to
           use, and starving the others for as long as the transaction lives.
        3. **`attempts + 1` here, at claim time.** A worker that is OOM-killed
           never reaches its failure handler, so counting at failure time means
           a job that kills its worker is retried forever.
        4. **`run_after <= :now`.** Backoff is a timestamp, not a sleep. A
           retrying job is simply invisible to this query until its time comes,
           which is what lets a retry outlive the worker that scheduled it.
        """
        row = (
            self._session.execute(
                text(
                    """
                    WITH claimed AS (
                        SELECT id FROM jobs
                        WHERE status = 'QUEUED'
                          AND run_after <= :now
                          AND type = ANY(:types)
                        ORDER BY priority, run_after
                        FOR UPDATE SKIP LOCKED
                        LIMIT 1
                    )
                    UPDATE jobs j
                    SET status = 'RUNNING',
                        locked_by = :worker_id,
                        lease_expires_at = :now + make_interval(secs => :lease_seconds),
                        attempts = j.attempts + 1,
                        updated_at = :now
                    FROM claimed c
                    WHERE j.id = c.id
                    RETURNING j.*
                    """
                ),
                {
                    "now": now,
                    "types": list(types),
                    "worker_id": worker_id,
                    "lease_seconds": float(lease_seconds),
                },
            )
            .mappings()
            .first()
        )
        return _job_from_mapping(row) if row is not None else None

    def heartbeat(
        self, job_id: UUID, *, worker_id: str, lease_seconds: int, now: datetime
    ) -> LeaseState:
        """Extend the lease, and find out whether this worker still owns it.

        `AND locked_by = :worker_id` is the clause that matters. If this worker
        was paused long enough for the reaper to declare it dead, the job has
        been requeued and possibly claimed by someone else -- the UPDATE then
        matches nothing and the caller is told `LOST`. A heartbeat that skipped
        the ownership check would cheerfully extend a lease belonging to
        another worker, and two processes would run the same job to completion.

        The same statement reports cancellation, because it is already the one
        query the worker makes on a timer. Asking "was I cancelled?" separately
        would be a second round trip to learn something this row already knows.
        """
        row = self._session.execute(
            text(
                """
                UPDATE jobs
                SET lease_expires_at = :now + make_interval(secs => :lease_seconds),
                    updated_at = :now
                WHERE id = :id
                  AND locked_by = :worker_id
                  AND status IN ('RUNNING', 'CANCEL_REQUESTED')
                RETURNING status
                """
            ),
            {
                "id": job_id,
                "worker_id": worker_id,
                "lease_seconds": float(lease_seconds),
                "now": now,
            },
        ).first()
        if row is None:
            return LeaseState.LOST
        return LeaseState.CANCEL_REQUESTED if row[0] == "CANCEL_REQUESTED" else LeaseState.EXTENDED

    def complete(self, job_id: UUID, *, owner: str | None, now: datetime) -> bool:
        """Mark a job done — but only if this worker still holds it.

        `owner` is the guard, and it is not decoration. A worker can lose its
        lease without ever knowing: pause it long enough (a stop-the-world GC,
        a hypervisor migration, a laptop lid) and the reaper concludes it is
        dead, requeues the job, and a second worker claims it. If the first
        worker then wakes up and writes COMPLETED, it stamps a terminal status
        over a job another process is actively running — and the second
        worker's own write lands afterwards, on a row nobody believes is in
        flight.

        With the guard, a worker whose lease was stolen writes nothing and
        finds out (`False`), which is the only safe outcome. The side effects
        it already performed are made harmless by the consumer's idempotency
        key, not by this check — that is the division of labour ADR-004
        describes as "at-least-once delivery plus idempotent consumers".
        """
        result = self._session.execute(
            text(
                """
                UPDATE jobs
                SET status = 'COMPLETED',
                    lease_expires_at = NULL,
                    last_error = NULL,
                    updated_at = :now
                WHERE id = :id
                  -- Cast required: `:owner IS NULL` alone gives Postgres
                  -- nothing to infer a type from, and it refuses the
                  -- statement rather than guessing.
                  AND (CAST(:owner AS TEXT) IS NULL OR locked_by = CAST(:owner AS TEXT))
                  AND status IN ('RUNNING', 'CANCEL_REQUESTED')
                """
            ),
            {"id": job_id, "owner": owner, "now": now},
        )
        return _rows_affected(result) > 0

    def fail(
        self,
        job_id: UUID,
        *,
        error: str,
        retry_at: datetime | None,
        owner: str | None,
        now: datetime,
    ) -> bool:
        """Record a failure: back to QUEUED with a future `run_after`, or DEAD.

        Ownership-guarded for the same reason `complete` is — see there.

        `error` is truncated. It is written from an exception message, and an
        exception message is attacker-influenced in at least one path here (the
        parse error from a malformed CSV). An unbounded TEXT written on every
        attempt of every job is a patient way to fill a disk.
        """
        result = self._session.execute(
            text(
                """
                UPDATE jobs
                SET status = CASE
                        WHEN CAST(:retry_at AS TIMESTAMPTZ) IS NULL THEN 'DEAD'
                        ELSE 'QUEUED'
                    END,
                    run_after = COALESCE(CAST(:retry_at AS TIMESTAMPTZ), run_after),
                    lease_expires_at = NULL,
                    last_error = :error,
                    updated_at = :now
                WHERE id = :id
                  -- Cast required: `:owner IS NULL` alone gives Postgres
                  -- nothing to infer a type from, and it refuses the
                  -- statement rather than guessing.
                  AND (CAST(:owner AS TEXT) IS NULL OR locked_by = CAST(:owner AS TEXT))
                  AND status IN ('RUNNING', 'CANCEL_REQUESTED')
                """
            ),
            {
                "id": job_id,
                "retry_at": retry_at,
                "error": error[:_MAX_JOB_ERROR_CHARS],
                "owner": owner,
                "now": now,
            },
        )
        return _rows_affected(result) > 0

    def mark_cancelled(self, job_id: UUID, *, owner: str | None, now: datetime) -> bool:
        result = self._session.execute(
            text(
                """
                UPDATE jobs
                SET status = 'CANCELLED', lease_expires_at = NULL, updated_at = :now
                WHERE id = :id
                  -- Cast required: `:owner IS NULL` alone gives Postgres
                  -- nothing to infer a type from, and it refuses the
                  -- statement rather than guessing.
                  AND (CAST(:owner AS TEXT) IS NULL OR locked_by = CAST(:owner AS TEXT))
                  AND status IN ('RUNNING', 'CANCEL_REQUESTED')
                """
            ),
            {"id": job_id, "owner": owner, "now": now},
        )
        return _rows_affected(result) > 0

    def request_cancellation(self, job_id: UUID, *, now: datetime) -> bool:
        """Ask a job to stop, in whichever way its current state allows.

        A QUEUED job is cancelled outright: nothing has started, so there is
        nobody to cooperate with, and leaving it QUEUED would mean some worker
        later picks up work the user has already withdrawn. A RUNNING job moves
        to CANCEL_REQUESTED and **keeps its lease** -- it is still being worked
        on, and clearing the lease here would let the reaper requeue the very
        job we are trying to stop. A terminal job is left alone, and `False`
        says so.
        """
        result = self._session.execute(
            text(
                """
                UPDATE jobs
                SET status = CASE
                        WHEN status = 'QUEUED' THEN 'CANCELLED'
                        ELSE 'CANCEL_REQUESTED'
                    END,
                    updated_at = :now
                WHERE id = :id
                  AND status IN ('QUEUED', 'RUNNING')
                """
            ),
            {"id": job_id, "now": now},
        )
        return _rows_affected(result) > 0

    def reap_expired_leases(self, *, now: datetime) -> int:
        """Recover jobs whose worker stopped heartbeating.

        The only thing standing between `kill -9` and work that silently never
        happens. A row lock could not do this job: it dies with its connection
        and is invisible from outside, so nothing could tell "a worker is busy"
        from "a worker is gone". `lease_expires_at < now()` is a fact any
        process can read.

        Jobs that have also spent their attempt budget go DEAD rather than back
        to QUEUED. Without that branch a job that reliably kills its worker is
        reaped, requeued, and kills the next one -- forever, with `attempts`
        climbing past `max_attempts` and nothing ever looking at it.
        """
        result = self._session.execute(
            text(
                """
                UPDATE jobs
                SET status = CASE
                        WHEN attempts >= max_attempts THEN 'DEAD'
                        ELSE 'QUEUED'
                    END,
                    lease_expires_at = NULL,
                    run_after = :now,
                    last_error = COALESCE(last_error, 'lease expired; worker presumed dead'),
                    updated_at = :now
                WHERE status IN ('RUNNING', 'CANCEL_REQUESTED')
                  AND lease_expires_at < :now
                """
            ),
            {"now": now},
        )
        return _rows_affected(result)

    # --- reading --------------------------------------------------------------

    def get(self, job_id: UUID) -> Job | None:
        row = self._session.get(JobRow, job_id)
        if row is not None:
            # The raw statements above bypass the ORM, so an instance already
            # in this session's identity map can be stale. Refreshing keeps
            # "claim it, then read it" honest within one session -- which is
            # exactly what the tests do.
            self._session.refresh(row)
        return _to_job(row) if row else None

    def get_by_idempotency_key(self, key: str) -> Job | None:
        row = self._session.scalars(
            select(JobRow).where(JobRow.idempotency_key == key).order_by(JobRow.created_at.desc())
        ).first()
        return _to_job(row) if row else None

    def list_for_idempotency_prefix(self, prefix: str) -> list[Job]:
        rows = self._session.scalars(
            select(JobRow)
            .where(JobRow.idempotency_key.startswith(prefix))
            .order_by(JobRow.created_at)
        ).all()
        return [_to_job(row) for row in rows]


def _to_experiment(row: ExperimentRow) -> Experiment:
    return Experiment(
        id=row.id,
        execution_id=row.execution_id,
        plan_version_id=row.plan_version_id,
        kind=cast(ExperimentKind, row.kind),
        model_key=row.model_key,
        hyperparams=dict(row.hyperparams),
        validation_spec=dict(row.validation_spec),
        executor_version=row.executor_version,
        sandbox_image=row.sandbox_image,
        created_at=row.created_at,
    )


def _to_experiment_run(row: ExperimentRunRow) -> ExperimentRun:
    return ExperimentRun(
        id=row.id,
        experiment_id=row.experiment_id,
        fold_index=row.fold_index,
        status=cast(ExperimentRunStatus, row.status),
        resource_usage=dict(row.resource_usage) if row.resource_usage else None,
        artifact_uri=row.artifact_uri,
        started_at=row.started_at,
        finished_at=row.finished_at,
    )


class SqlAlchemyExperimentRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add_experiment(self, experiment: Experiment) -> None:
        self._session.add(
            ExperimentRow(
                id=experiment.id,
                execution_id=experiment.execution_id,
                plan_version_id=experiment.plan_version_id,
                kind=experiment.kind,
                model_key=experiment.model_key,
                hyperparams=experiment.hyperparams,
                validation_spec=experiment.validation_spec,
                executor_version=experiment.executor_version,
                sandbox_image=experiment.sandbox_image,
                created_at=experiment.created_at,
            )
        )

    def get_by_execution_and_plan(
        self, execution_id: UUID, plan_version_id: UUID
    ) -> Experiment | None:
        row = self._session.scalars(
            select(ExperimentRow).where(
                ExperimentRow.execution_id == execution_id,
                ExperimentRow.plan_version_id == plan_version_id,
            )
        ).first()
        return _to_experiment(row) if row else None

    def add_run(self, run: ExperimentRun) -> None:
        self._session.add(
            ExperimentRunRow(
                id=run.id,
                experiment_id=run.experiment_id,
                fold_index=run.fold_index,
                status=run.status,
                resource_usage=run.resource_usage,
                artifact_uri=run.artifact_uri,
                started_at=run.started_at,
                finished_at=run.finished_at,
            )
        )

    def add_metrics(self, metrics: list[Metric]) -> None:
        self._session.add_all(
            MetricRow(
                id=metric.id,
                experiment_run_id=metric.experiment_run_id,
                name=metric.name,
                value=metric.value,
            )
            for metric in metrics
        )

    def list_experiments(self, execution_id: UUID) -> list[Experiment]:
        rows = self._session.scalars(
            select(ExperimentRow)
            .where(ExperimentRow.execution_id == execution_id)
            .order_by(ExperimentRow.created_at)
        ).all()
        return [_to_experiment(row) for row in rows]

    def list_runs(self, experiment_id: UUID) -> list[ExperimentRun]:
        rows = self._session.scalars(
            select(ExperimentRunRow)
            .where(ExperimentRunRow.experiment_id == experiment_id)
            # NULLS FIRST so a holdout run (fold_index NULL) sorts ahead of
            # numbered folds rather than being appended after them, which is
            # the order a reader expects when both exist.
            .order_by(ExperimentRunRow.fold_index.asc().nullsfirst())
        ).all()
        return [_to_experiment_run(row) for row in rows]

    def list_metrics(self, experiment_run_id: UUID) -> list[Metric]:
        rows = self._session.scalars(
            select(MetricRow)
            .where(MetricRow.experiment_run_id == experiment_run_id)
            .order_by(MetricRow.name)
        ).all()
        return [
            Metric(
                id=row.id,
                experiment_run_id=row.experiment_run_id,
                name=row.name,
                value=row.value,
            )
            for row in rows
        ]


class SqlAlchemyEvidenceRepository:
    """`evidence`, `claims` and `claim_evidence`.

    No `commit` anywhere in here. The whole collection — evidence, claims and
    edges — is one transaction owned by the application service, because a
    partial commit would leave a claim pointing at evidence that was never
    written, or evidence with no claim attached, and either reads as a
    different conclusion than the one the derivation reached.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def add_evidence(self, evidence: list[Evidence]) -> None:
        self._session.add_all(
            EvidenceRow(
                id=item.id,
                investigation_id=item.investigation_id,
                project_id=item.project_id,
                kind=item.kind,
                payload=item.payload,
                dataset_version_id=item.dataset_version_id,
                execution_id=item.execution_id,
                experiment_id=item.experiment_id,
                tool=item.tool,
                tool_version=item.tool_version,
                parameters=item.parameters,
                derivation_key=item.derivation_key,
                created_at=item.created_at,
            )
            for item in evidence
        )

    def add_claims(self, claims: list[Claim]) -> None:
        self._session.add_all(
            ClaimRow(
                id=claim.id,
                investigation_id=claim.investigation_id,
                project_id=claim.project_id,
                text=claim.text,
                status=claim.status,
                # `Decimal(str(x))` and not `Decimal(x)`: the binary float
                # 0.85 is 0.84999999999999997779..., and handing that to
                # NUMERIC(3,2) quantises a value nobody wrote. Going through
                # the decimal string keeps the number the caller meant.
                confidence=None if claim.confidence is None else Decimal(str(claim.confidence)),
                created_by=claim.created_by,
                derivation_key=claim.derivation_key,
                created_at=claim.created_at,
            )
            for claim in claims
        )

    def link(self, links: list[ClaimEvidence]) -> None:
        """Insert edges, ignoring ones already present.

        `ON CONFLICT DO NOTHING` against the primary key rather than a
        read-then-write: collection is idempotent, and a redelivered job
        re-deriving the identical edge must be a no-op, not an
        `IntegrityError` that aborts a transaction which had nothing wrong
        with it. The alternative — SELECT first — is the same TOCTOU race the
        queue avoids, with two round trips instead of one.
        """
        if not links:
            return
        self._session.execute(
            pg_insert(ClaimEvidenceRow)
            .values(
                [
                    {
                        "claim_id": link.claim_id,
                        "evidence_id": link.evidence_id,
                        "relation": link.relation,
                        "weight": None if link.weight is None else Decimal(str(link.weight)),
                    }
                    for link in links
                ]
            )
            .on_conflict_do_nothing(constraint="claim_evidence_pk")
        )

    def list_for_investigation(self, investigation_id: UUID) -> list[Evidence]:
        rows = self._session.scalars(
            select(EvidenceRow)
            .where(EvidenceRow.investigation_id == investigation_id)
            .order_by(EvidenceRow.created_at, EvidenceRow.derivation_key)
        ).all()
        return [_to_evidence(row) for row in rows]

    def list_claims(self, investigation_id: UUID) -> list[Claim]:
        rows = self._session.scalars(
            select(ClaimRow)
            .where(ClaimRow.investigation_id == investigation_id)
            .order_by(ClaimRow.created_at)
        ).all()
        return [_to_claim(row) for row in rows]

    def list_links(self, investigation_id: UUID) -> list[ClaimEvidence]:
        """Every edge of one investigation's graph.

        Joined against `claims` rather than filtered by a denormalised
        `investigation_id` on the edge table: an edge has no identity of its
        own, and giving it a copy of the investigation would be a third place
        for the same fact to be wrong.
        """
        rows = self._session.scalars(
            select(ClaimEvidenceRow)
            .join(ClaimRow, ClaimRow.id == ClaimEvidenceRow.claim_id)
            .where(ClaimRow.investigation_id == investigation_id)
            .order_by(ClaimEvidenceRow.claim_id, ClaimEvidenceRow.evidence_id)
        ).all()
        return [
            ClaimEvidence(
                claim_id=row.claim_id,
                evidence_id=row.evidence_id,
                relation=cast(Any, row.relation),
                weight=None if row.weight is None else float(row.weight),
            )
            for row in rows
        ]


def _to_evidence(row: EvidenceRow) -> Evidence:
    return Evidence(
        id=row.id,
        investigation_id=row.investigation_id,
        project_id=row.project_id,
        kind=row.kind,
        payload=row.payload,
        derivation_key=row.derivation_key,
        tool=row.tool,
        tool_version=row.tool_version,
        parameters=row.parameters,
        created_at=row.created_at,
        dataset_version_id=row.dataset_version_id,
        execution_id=row.execution_id,
        experiment_id=row.experiment_id,
    )


def _to_claim(row: ClaimRow) -> Claim:
    return Claim(
        id=row.id,
        investigation_id=row.investigation_id,
        project_id=row.project_id,
        text=row.text,
        status=cast(ClaimStatus, row.status),
        created_by=cast(ClaimAuthor, row.created_by),
        created_at=row.created_at,
        # NUMERIC arrives as `Decimal`; the domain works in floats. Converting
        # here rather than in the service keeps `Decimal` from being a type
        # the application layer has to know about at all.
        confidence=None if row.confidence is None else float(row.confidence),
        derivation_key=row.derivation_key,
    )


class SqlAlchemySkepticReportRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, report: SkepticReport) -> None:
        self._session.add(
            SkepticReportRow(
                id=report.id,
                investigation_id=report.investigation_id,
                execution_id=report.execution_id,
                verdict=report.verdict,
                findings=report.findings,
                narrative=report.narrative,
                policy_version=report.policy_version,
                created_at=report.created_at,
            )
        )

    def get_for_execution(self, execution_id: UUID) -> SkepticReport | None:
        row = self._session.scalars(
            select(SkepticReportRow).where(SkepticReportRow.execution_id == execution_id)
        ).first()
        return _to_skeptic_report(row) if row else None

    def list_for_investigation(self, investigation_id: UUID) -> list[SkepticReport]:
        rows = self._session.scalars(
            select(SkepticReportRow)
            .where(SkepticReportRow.investigation_id == investigation_id)
            .order_by(SkepticReportRow.created_at)
        ).all()
        return [_to_skeptic_report(row) for row in rows]

    def set_narrative(self, report_id: UUID, narrative: str) -> None:
        self._session.execute(
            update(SkepticReportRow)
            .where(SkepticReportRow.id == report_id)
            .values(narrative=narrative)
        )


class SqlAlchemyDecisionRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, decision: Decision) -> None:
        self._session.add(
            DecisionRow(
                id=decision.id,
                investigation_id=decision.investigation_id,
                recommendation=decision.recommendation,
                confidence=decision.confidence,
                reasoning=decision.reasoning,
                tradeoffs=decision.tradeoffs,
                limitations=decision.limitations,
                next_steps=decision.next_steps,
                cited_evidence=decision.cited_evidence,
                created_at=decision.created_at,
            )
        )

    def get_for_investigation(self, investigation_id: UUID) -> Decision | None:
        row = self._session.scalars(
            select(DecisionRow).where(DecisionRow.investigation_id == investigation_id)
        ).first()
        if row is None:
            return None
        return Decision(
            id=row.id,
            investigation_id=row.investigation_id,
            recommendation=row.recommendation,
            confidence=cast(Any, row.confidence),
            reasoning=row.reasoning,
            tradeoffs=list(row.tradeoffs),
            limitations=list(row.limitations),
            next_steps=list(row.next_steps),
            cited_evidence=list(row.cited_evidence),
            created_at=row.created_at,
        )


def _to_skeptic_report(row: SkepticReportRow) -> SkepticReport:
    return SkepticReport(
        id=row.id,
        investigation_id=row.investigation_id,
        execution_id=row.execution_id,
        verdict=cast(Any, row.verdict),
        findings=list(row.findings),
        policy_version=row.policy_version,
        created_at=row.created_at,
        narrative=row.narrative,
    )


class SqlAlchemyAgentRunRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, run: AgentRun) -> None:
        self._session.add(
            AgentRunRow(
                id=run.id,
                investigation_id=run.investigation_id,
                node=run.node,
                kind=run.kind,
                model=run.model,
                llm_calls=run.llm_calls,
                prompt_tokens=run.prompt_tokens,
                completion_tokens=run.completion_tokens,
                duration_ms=run.duration_ms,
                status=run.status,
                error=run.error,
                correlation_id=run.correlation_id,
                started_at=run.started_at,
            )
        )

    def list_for_investigation(self, investigation_id: UUID) -> list[AgentRun]:
        rows = self._session.scalars(
            select(AgentRunRow)
            .where(AgentRunRow.investigation_id == investigation_id)
            # `id` breaks ties so two rows with one timestamp still come back
            # in a stable order, which a UI diffing successive polls relies on.
            .order_by(AgentRunRow.started_at, AgentRunRow.id)
        )
        return [
            AgentRun(
                id=row.id,
                investigation_id=row.investigation_id,
                node=row.node,
                kind=cast(Any, row.kind),
                status=cast(Any, row.status),
                duration_ms=row.duration_ms,
                started_at=row.started_at,
                llm_calls=row.llm_calls,
                prompt_tokens=row.prompt_tokens,
                completion_tokens=row.completion_tokens,
                model=row.model,
                error=row.error,
                correlation_id=row.correlation_id,
            )
            for row in rows
        ]


class SqlAlchemyAuditLogRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, entry: AuditEntry) -> None:
        self._session.add(
            AuditLogRow(
                id=entry.id,
                actor_user_id=entry.actor_user_id,
                action=entry.action,
                resource_type=entry.resource_type,
                resource_id=entry.resource_id,
                result=entry.result,
                correlation_id=entry.correlation_id,
                details=entry.details or {},
            )
        )
