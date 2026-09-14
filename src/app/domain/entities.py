"""Domain entities.

Plain frozen dataclasses, not ORM models. The application layer works with
these, so its logic is testable without a database and cannot accidentally
depend on SQLAlchemy behaviour like lazy loading or identity-map caching.
Mapping to and from rows is the infrastructure adapter's job.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

Role = Literal["user", "admin"]

# The closed set the `dataset_findings` CHECK constraint enforces and the
# week-11 verdict policy switches on. Declared once, here, so the database
# constraint and the Python code cannot drift apart.
Severity = Literal["info", "warning", "critical"]


@dataclass(frozen=True)
class User:
    id: UUID
    email: str
    password_hash: str
    role: Role
    is_active: bool


@dataclass(frozen=True)
class RefreshToken:
    id: UUID
    user_id: UUID
    # One login session. Reuse of any token in the family revokes all of it.
    family_id: UUID
    token_hash: bytes
    expires_at: datetime
    used_at: datetime | None = None
    revoked_at: datetime | None = None

    def is_usable(self, *, now: datetime) -> bool:
        return self.used_at is None and self.revoked_at is None and self.expires_at > now


@dataclass(frozen=True)
class Project:
    id: UUID
    owner_id: UUID
    name: str
    description: str | None
    created_at: datetime


@dataclass(frozen=True)
class Dataset:
    id: UUID
    project_id: UUID
    name: str
    created_at: datetime


@dataclass(frozen=True)
class DatasetVersion:
    id: UUID
    dataset_id: UUID
    version: int
    storage_uri: str
    checksum_sha256: bytes
    size_bytes: int
    created_by: UUID
    created_at: datetime


@dataclass(frozen=True)
class StoredObject:
    """Result of streaming bytes into object storage.

    Lives in the domain rather than beside the S3 client because the
    application layer's port has to name it, and `application/` may not
    import `infrastructure/`.
    """

    storage_uri: str
    checksum_sha256: bytes
    size_bytes: int


@dataclass(frozen=True)
class DatasetProfile:
    """A deterministic profile of one immutable dataset version.

    At most one exists per version (a UNIQUE constraint, not a convention),
    and it is never updated — which is what lets it be cached without any
    invalidation logic and cited as evidence months later.
    """

    id: UUID
    dataset_version_id: UUID
    profile: dict[str, Any]
    profiler_version: str
    computed_at: datetime


@dataclass(frozen=True)
class DatasetFinding:
    """One structural or leakage observation about a dataset version.

    `detector` and `detector_version` are on the finding rather than only on
    the profile because week 5 measures precision and recall per detector
    version; a finding that cannot say which version produced it is a finding
    the evaluation harness cannot score.
    """

    id: UUID
    dataset_version_id: UUID
    code: str
    severity: Severity
    column_name: str | None
    confidence: float | None
    detail: dict[str, Any]
    detector: str
    detector_version: str
    created_at: datetime


InvestigationStatus = Literal[
    "CREATED",
    "UNDERSTANDING",
    "INVESTIGATING",
    "PLANNING",
    "AWAITING_APPROVAL",
    "EXECUTING",
    "EVALUATING",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "NEEDS_LLM",
]

PlanVersionStatus = Literal["PROPOSED", "APPROVED", "REJECTED", "SUPERSEDED"]
PlanAuthor = Literal["planner_agent", "user"]


@dataclass(frozen=True)
class Investigation:
    """One question asked of one dataset version.

    Minimal in week 6: it exists because `plans.investigation_id` points at it
    and plan versioning is untestable without one. Week 7 drives `status` and
    `thread_id` through the LangGraph state machine.
    """

    id: UUID
    project_id: UUID
    dataset_version_id: UUID
    user_request: str
    status: InvestigationStatus
    problem_spec: dict[str, Any] | None
    created_by: UUID
    created_at: datetime
    revision_count: int = 0
    thread_id: str | None = None


@dataclass(frozen=True)
class Plan:
    """A container for the versions of one plan. Carries no content itself."""

    id: UUID
    investigation_id: UUID
    created_at: datetime


@dataclass(frozen=True)
class PlanVersion:
    """One proposed or approved experiment specification.

    `spec` is the raw `PlanSpec` document as stored. It is kept as a dict
    rather than a parsed `PlanSpec` so a row written under an older
    `spec_version` can always be read back — a schema change must not make
    historical plans unloadable, because an approved plan is an audit record.
    """

    id: UUID
    plan_id: UUID
    version: int
    spec: dict[str, Any]
    status: PlanVersionStatus
    created_by: PlanAuthor
    created_at: datetime
    rationale: str | None = None
    approved_by: UUID | None = None
    approved_at: datetime | None = None


ExecutionStatus = Literal[
    "CREATED",
    "QUEUED",
    "RUNNING",
    "VALIDATING",
    "COMPLETED",
    "FAILED",
    "CANCEL_REQUESTED",
    "CANCELLED",
]


@dataclass(frozen=True)
class Execution:
    """One approved plan version, on its way to being run.

    Created inside the approval transaction (`hld.md` §4.4), so an approval
    that commits always has an execution to resume into and one that fails
    leaves neither. `idempotency_key` is unique: approving the same plan
    version twice cannot produce two executions, which is what week 8's queue
    relies on when it redelivers a job.

    `project_id` is denormalised from the investigation — `data-model.md`
    labels it an authz shortcut. It is the first table to carry one, and it
    exists so an execution's owner is one indexed read away rather than four.
    """

    id: UUID
    investigation_id: UUID
    plan_version_id: UUID
    project_id: UUID
    status: ExecutionStatus
    idempotency_key: str
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_code: str | None = None


ExperimentKind = Literal["BASELINE", "CANDIDATE"]
ExperimentRunStatus = Literal["RUNNING", "COMPLETED", "FAILED"]


@dataclass(frozen=True)
class Experiment:
    """One approved plan, executed once.

    `executor_version` and `sandbox_image` are the reproducibility record and
    are not decoration. "Same spec + same dataset bytes = same numbers" is the
    claim the whole evidence model rests on, and it is only true while the
    code and the library versions are held still. Without these two columns, a
    rerun that disagrees with a stored result has no explanation — "the data
    changed", "our code changed" and "scikit-learn changed" would all look
    identical.
    """

    id: UUID
    execution_id: UUID
    plan_version_id: UUID
    kind: ExperimentKind
    model_key: str
    hyperparams: dict[str, Any]
    validation_spec: dict[str, Any]
    executor_version: str
    sandbox_image: str
    created_at: datetime


@dataclass(frozen=True)
class ExperimentRun:
    """One fold of one experiment.

    Per fold rather than per experiment, because week 11's Skeptic judges an
    improvement against fold-to-fold variance. A mean stored at write time has
    already thrown away the only evidence that could support or refute it.

    `resource_usage` carries `exit_reason`, which ADR-005 requires: a user told
    only "failed" cannot act, while one told `oom_killed` knows to shrink the
    model and one told `timeout` knows to cut the folds.
    """

    id: UUID
    experiment_id: UUID
    fold_index: int | None
    status: ExperimentRunStatus
    resource_usage: dict[str, Any] | None = None
    artifact_uri: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


@dataclass(frozen=True)
class Metric:
    """One measured number.

    A row rather than a JSONB key so that "every pr_auc in this investigation"
    is an indexed join, and so a metric name that nothing computes is a
    constraint violation rather than a key silently absent from a document.
    """

    id: UUID
    experiment_run_id: UUID
    name: str
    value: float
