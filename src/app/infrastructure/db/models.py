"""SQLAlchemy mapped classes.

These mirror the migrations; the migrations remain the source of truth for
the schema (they are what actually runs against the database). Keeping the
mapped classes separate from `domain.entities` is what lets the domain stay
free of SQLAlchemy, at the cost of an explicit mapping step in the
repositories — a cost worth paying, since it is also what stops ORM
behaviour leaking into business logic.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    LargeBinary,
    Numeric,
    SmallInteger,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, INET, JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(Text)
    password_hash: Mapped[str] = mapped_column(Text)
    role: Mapped[str] = mapped_column(Text, server_default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, server_default="true")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RefreshTokenRow(Base):
    __tablename__ = "refresh_tokens"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    family_id: Mapped[UUID] = mapped_column()
    token_hash: Mapped[bytes] = mapped_column(LargeBinary)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    replaced_by: Mapped[UUID | None] = mapped_column(ForeignKey("refresh_tokens.id"))
    user_agent: Mapped[str | None] = mapped_column(Text)
    ip: Mapped[str | None] = mapped_column(INET)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ProjectRow(Base):
    __tablename__ = "projects"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    owner_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DatasetRow(Base):
    __tablename__ = "datasets"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DatasetVersionRow(Base):
    __tablename__ = "dataset_versions"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    dataset_id: Mapped[UUID] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    storage_uri: Mapped[str] = mapped_column(Text)
    checksum_sha256: Mapped[bytes] = mapped_column(LargeBinary)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    row_count: Mapped[int | None] = mapped_column(BigInteger)
    column_count: Mapped[int | None] = mapped_column(Integer)
    created_by: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DatasetProfileRow(Base):
    __tablename__ = "dataset_profiles"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    dataset_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="CASCADE")
    )
    profile: Mapped[dict[str, Any]] = mapped_column(JSONB)
    profiler_version: Mapped[str] = mapped_column(Text)
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class DatasetFindingRow(Base):
    __tablename__ = "dataset_findings"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    dataset_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="CASCADE")
    )
    code: Mapped[str] = mapped_column(Text)
    severity: Mapped[str] = mapped_column(Text)
    column_name: Mapped[str | None] = mapped_column(Text)
    # Numeric maps to Decimal, not float — the repository converts at the
    # boundary so the domain entity keeps a plain float and nothing above
    # infrastructure has to know the column is NUMERIC.
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(3, 2))
    detail: Mapped[dict[str, Any]] = mapped_column(JSONB)
    detector: Mapped[str] = mapped_column(Text)
    detector_version: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class InvestigationRow(Base):
    __tablename__ = "investigations"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    project_id: Mapped[UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    dataset_version_id: Mapped[UUID] = mapped_column(ForeignKey("dataset_versions.id"))
    user_request: Mapped[str] = mapped_column(Text)
    problem_spec: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(Text, server_default="CREATED")
    thread_id: Mapped[str | None] = mapped_column(Text)
    revision_count: Mapped[int] = mapped_column(Integer, server_default="0")
    human_revision_count: Mapped[int] = mapped_column(Integer, server_default="0")
    created_by: Mapped[UUID] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PlanRow(Base):
    __tablename__ = "plans"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PlanVersionRow(Base):
    __tablename__ = "plan_versions"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    plan_id: Mapped[UUID] = mapped_column(ForeignKey("plans.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    spec: Mapped[dict[str, Any]] = mapped_column(JSONB)
    rationale: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="PROPOSED")
    created_by: Mapped[str] = mapped_column(Text)
    approved_by: Mapped[UUID | None] = mapped_column(ForeignKey("users.id"))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ExecutionRow(Base):
    __tablename__ = "executions"

    # One composite foreign key, not two independent ones. `project_id` is
    # denormalised from the investigation as an authz shortcut, which makes it
    # a second source of truth — so the database enforces that the two agree.
    # Two separate keys would each be satisfied by an execution whose
    # investigation belongs to project A while its `project_id` claims project
    # B, and every authorization query trusts the shortcut: a cross-project
    # IDOR created by the optimisation itself.
    #
    # Declared here even though `Base.metadata` never creates a table (Alembic
    # owns the DDL, and `tests/conftest.py` says why). This class is where the
    # schema is *read*; a model that omits the constraint carrying the security
    # property teaches the next reader the wrong shape.
    __table_args__ = (
        ForeignKeyConstraint(
            ["investigation_id", "project_id"],
            ["investigations.id", "investigations.project_id"],
            name="executions_investigation_project_fk",
            ondelete="CASCADE",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column()
    plan_version_id: Mapped[UUID] = mapped_column(ForeignKey("plan_versions.id"))
    project_id: Mapped[UUID] = mapped_column()
    status: Mapped[str] = mapped_column(Text, server_default="CREATED")
    idempotency_key: Mapped[str] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(Text)
    error_detail: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class JobRow(Base):
    """The queue table (ADR-004, migration `a4e93c17b508`).

    No relationships and no foreign keys, deliberately. A job is generic: the
    queue knows nothing about datasets, investigations or plans, and its
    `payload` is a JSONB document of ids the handler interprets. Giving it a
    `dataset_version_id` column would mean one nullable column per job type
    and a table that has to change every time a handler is added.
    """

    __tablename__ = "jobs"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    type: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(Text, server_default="QUEUED")
    priority: Mapped[int] = mapped_column(SmallInteger, server_default="100")
    attempts: Mapped[int] = mapped_column(SmallInteger, server_default="0")
    max_attempts: Mapped[int] = mapped_column(SmallInteger, server_default="3")
    idempotency_key: Mapped[str] = mapped_column(Text)
    run_after: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    locked_by: Mapped[str | None] = mapped_column(Text)
    last_error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ExperimentRow(Base):
    __tablename__ = "experiments"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    execution_id: Mapped[UUID] = mapped_column(ForeignKey("executions.id", ondelete="CASCADE"))
    plan_version_id: Mapped[UUID] = mapped_column(ForeignKey("plan_versions.id"))
    kind: Mapped[str] = mapped_column(Text)
    model_key: Mapped[str] = mapped_column(Text)
    hyperparams: Mapped[dict[str, Any]] = mapped_column(JSONB)
    validation_spec: Mapped[dict[str, Any]] = mapped_column(JSONB)
    executor_version: Mapped[str] = mapped_column(Text)
    sandbox_image: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ExperimentRunRow(Base):
    __tablename__ = "experiment_runs"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    experiment_id: Mapped[UUID] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"))
    fold_index: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(Text)
    resource_usage: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    artifact_uri: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MetricRow(Base):
    __tablename__ = "metrics"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    experiment_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiment_runs.id", ondelete="CASCADE")
    )
    name: Mapped[str] = mapped_column(Text)
    # Float(53) is Postgres DOUBLE PRECISION. These are measurements produced
    # by floating-point arithmetic, not money — NUMERIC would imply a
    # precision the computation never had.
    value: Mapped[float] = mapped_column(Float(53))


class EvidenceRow(Base):
    """`evidence` (migration `c1e7a90b3d64`).

    `investigation_id` and `project_id` carry no per-column `ForeignKey`: the
    constraint is the composite one declared below, pointing at
    `investigations (id, project_id)` so the denormalised project cannot
    disagree with the investigation's own.
    """

    __tablename__ = "evidence"
    __table_args__ = (
        ForeignKeyConstraint(
            ["investigation_id", "project_id"],
            ["investigations.id", "investigations.project_id"],
            ondelete="CASCADE",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column()
    project_id: Mapped[UUID] = mapped_column()
    kind: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    dataset_version_id: Mapped[UUID | None] = mapped_column(ForeignKey("dataset_versions.id"))
    execution_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("executions.id", ondelete="CASCADE")
    )
    experiment_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE")
    )
    tool: Mapped[str] = mapped_column(Text)
    tool_version: Mapped[str] = mapped_column(Text)
    parameters: Mapped[dict[str, Any]] = mapped_column(JSONB)
    derivation_key: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ClaimRow(Base):
    __tablename__ = "claims"
    __table_args__ = (
        ForeignKeyConstraint(
            ["investigation_id", "project_id"],
            ["investigations.id", "investigations.project_id"],
            ondelete="CASCADE",
        ),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column()
    project_id: Mapped[UUID] = mapped_column()
    text: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, server_default="PROPOSED")
    # NUMERIC(3,2) round-trips as `Decimal`, not `float` — the repository
    # converts at the boundary so the domain never handles one.
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(3, 2))
    created_by: Mapped[str] = mapped_column(Text)
    derivation_key: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ClaimEvidenceRow(Base):
    """`claim_evidence` — the graph's edges.

    The relation is part of the primary key, so re-recording the same edge is
    a conflict on a key rather than an UPDATE that would silently replace a
    different relation between the same two rows.
    """

    __tablename__ = "claim_evidence"

    claim_id: Mapped[UUID] = mapped_column(
        ForeignKey("claims.id", ondelete="CASCADE"), primary_key=True
    )
    evidence_id: Mapped[UUID] = mapped_column(
        ForeignKey("evidence.id", ondelete="CASCADE"), primary_key=True
    )
    relation: Mapped[str] = mapped_column(Text, primary_key=True)
    weight: Mapped[Decimal | None] = mapped_column(Numeric(3, 2))


class SkepticReportRow(Base):
    __tablename__ = "skeptic_reports"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE")
    )
    execution_id: Mapped[UUID] = mapped_column(ForeignKey("executions.id", ondelete="CASCADE"))
    verdict: Mapped[str] = mapped_column(Text)
    findings: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    narrative: Mapped[str | None] = mapped_column(Text)
    policy_version: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DecisionRow(Base):
    __tablename__ = "decisions"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE"), unique=True
    )
    recommendation: Mapped[str] = mapped_column(Text)
    confidence: Mapped[str] = mapped_column(Text)
    reasoning: Mapped[str] = mapped_column(Text)
    tradeoffs: Mapped[list[str]] = mapped_column(JSONB)
    limitations: Mapped[list[str]] = mapped_column(JSONB)
    next_steps: Mapped[list[str]] = mapped_column(JSONB)
    cited_evidence: Mapped[list[UUID]] = mapped_column(ARRAY(PG_UUID(as_uuid=True)))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AgentRunRow(Base):
    __tablename__ = "agent_runs"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    investigation_id: Mapped[UUID] = mapped_column(
        ForeignKey("investigations.id", ondelete="CASCADE")
    )
    node: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(Text)
    llm_calls: Mapped[int] = mapped_column(Integer)
    prompt_tokens: Mapped[int] = mapped_column(Integer)
    completion_tokens: Mapped[int] = mapped_column(Integer)
    duration_ms: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    correlation_id: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuditLogRow(Base):
    __tablename__ = "audit_logs"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    actor_user_id: Mapped[UUID | None] = mapped_column(ForeignKey("users.id"))
    # Never read — it exists for its side effect on flush order, and that is
    # load-bearing. Without a `relationship()`, SQLAlchemy's unit of work does
    # not order INSERTs across mappers by foreign key; it falls back to an
    # internal mapper sort, which put `audit_logs` before `users`, so
    # `register` staged the user and its audit row in one transaction and
    # failed the FK at commit. (`DatasetRow` -> `DatasetVersionRow` only works
    # without one because that fallback happens to sort them the right way.)
    # Declaring the dependency makes the order a fact the ORM knows rather
    # than an accident of naming. Flushing inside `add()` would also fix the
    # order, but would raise a duplicate-email violation there as a raw
    # `IntegrityError`, outside `UnitOfWork.commit`'s translation to a 409.
    actor: Mapped[UserRow | None] = relationship(UserRow, lazy="raise", viewonly=False)
    action: Mapped[str] = mapped_column(Text)
    resource_type: Mapped[str] = mapped_column(Text)
    resource_id: Mapped[UUID | None] = mapped_column()
    result: Mapped[str] = mapped_column(Text)
    correlation_id: Mapped[str | None] = mapped_column(Text)
    # `metadata` is reserved on a declarative class (it is the table
    # registry), so the attribute is renamed and the column keeps its name.
    details: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
