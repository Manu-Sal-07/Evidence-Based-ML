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
    #: The Skeptic's own loop budget above is D3's counter, not this one.
    #: A human asking for a plan change draws from a separate budget so an
    #: automatic revision the Skeptic already spent does not also cost the
    #: human their own turn at redirecting the plan.
    human_revision_count: int = 0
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


# --- the evidence graph (week 10, data-model.md §3.5) -------------------------

ClaimStatus = Literal[
    "PROPOSED",
    "SUPPORTED",
    "WEAKLY_SUPPORTED",
    "UNSUPPORTED",
    "CONTRADICTED",
]

# Who is allowed to author a claim. Note the absence: there is no
# `evidence_agent`. The evidence layer *records* — it derives rows from
# measurements and links them — and a component that both asserts a claim and
# supplies the evidence for it has marked its own homework.
ClaimAuthor = Literal["planner_agent", "skeptic_agent", "decision_agent", "user"]


@dataclass(frozen=True)
class Evidence:
    """One citable fact, with the provenance that makes it checkable.

    CONTEXT.md §32: every evidence object answers "where did this come from?"
    — hence `dataset_version_id`, `execution_id`, `experiment_id`, `tool` and
    `tool_version` on the row rather than in the payload. In the payload they
    would be a convention; as columns they are queryable, and "show me every
    number this sandbox image produced" is an index scan rather than a JSONB
    crawl.

    `derivation_key` is what makes collection idempotent. The resume job is
    delivered at least once (ADR-004), so a crash between the evidence write
    and the checkpoint write replays the node — and without a unique key the
    replay would write a second row saying the same thing, which the Skeptic
    would then count as two independent facts.
    """

    id: UUID
    investigation_id: UUID
    project_id: UUID
    kind: str
    payload: dict[str, Any]
    derivation_key: str
    tool: str
    tool_version: str
    parameters: dict[str, Any]
    created_at: datetime
    dataset_version_id: UUID | None = None
    execution_id: UUID | None = None
    experiment_id: UUID | None = None


@dataclass(frozen=True)
class Claim:
    """An assertion somebody made, which evidence then bears on.

    The text is prose and may come from a model — the planner's rationale for
    a plan is exactly such a claim. What is never from a model is the
    `status`: it starts `PROPOSED` and is moved only by week 11's
    deterministic verdict policy. An LLM that could write `SUPPORTED` into
    this column would be an LLM enforcing something, which §9 forbids.

    `confidence` stays NULL until a policy computes one. A number invented at
    creation time would be a confidence in nothing.
    """

    id: UUID
    investigation_id: UUID
    project_id: UUID
    text: str
    status: ClaimStatus
    created_by: ClaimAuthor
    created_at: datetime
    confidence: float | None = None
    #: NULL for a claim a human typed. Set for a claim derived from a row, so
    #: that re-deriving it is a no-op rather than a duplicate.
    derivation_key: str | None = None


@dataclass(frozen=True)
class ClaimEvidence:
    """One edge of the evidence graph.

    The graph is modelled as a join table rather than as `claims.evidence_ids
    UUID[]`, and that is the week's database decision: an array cannot carry
    the relation, cannot be foreign-keyed, and answers "what else does this
    evidence bear on?" only by scanning every claim.

    `relation` is computed, never asserted. For a model comparison it is the
    sign of the signed delta — so a candidate that lost produces a
    CONTRADICTS edge against the claim its own author wrote.
    """

    claim_id: UUID
    evidence_id: UUID
    relation: Literal["SUPPORTS", "CONTRADICTS"]
    weight: float | None = None


# --- the Skeptic and the Decision (week 11, data-model.md §3.6) ---------------

Verdict = Literal["SUPPORTED", "WEAKLY_SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]
Confidence = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class SkepticReport:
    """One execution, judged.

    `findings` is stored as plain dicts (`dict[str, Any]`), not as
    `domain.skeptic.SkepticFinding` objects — the same reason `PlanVersion.spec`
    is a dict rather than a `PlanSpec`: an older row must stay loadable if a
    finding gains a field, and reviving it through the same validated shape
    the policy produced is `application/skeptic.py`'s job, not this
    entity's.
    """

    id: UUID
    investigation_id: UUID
    execution_id: UUID
    verdict: Verdict
    findings: list[dict[str, Any]]
    policy_version: str
    created_at: datetime
    narrative: str | None = None


@dataclass(frozen=True)
class Decision:
    """The one final answer for an investigation.

    `recommendation` and `confidence` are computed by deterministic code from
    the verdict; `reasoning`, `tradeoffs`, `limitations` and `next_steps` are
    the LLM's prose. `cited_evidence` is validated before this entity is ever
    constructed — see `domain/decision.py` — so by the time a `Decision`
    exists, every id in it is already known to belong to this investigation.
    """

    id: UUID
    investigation_id: UUID
    recommendation: str
    confidence: Confidence
    reasoning: str
    tradeoffs: list[str]
    limitations: list[str]
    next_steps: list[str]
    cited_evidence: list[UUID]
    created_at: datetime


NodeKind = Literal["LLM", "DETERMINISTIC"]
AgentRunStatus = Literal["OK", "FAILED", "ERROR"]


@dataclass(frozen=True)
class AgentRun:
    """One execution of one graph node: what it cost and how long it took.

    **One row per execution, not per node.** A node redelivered after a lease
    was reaped really did run twice and really did spend its tokens twice, so
    it gets two rows. Every other table in this project is made idempotent so
    a duplicate delivery changes nothing; this one deliberately is not,
    because it is a ledger of what happened, and a ledger that deduplicates
    attempts under-reports cost in exactly the runs that went wrong.

    `status` distinguishes the two ways a node can fail. FAILED is the graph's
    own handled failure — the node recorded an error in state and `error`
    carries its code. ERROR means the node raised, the job will be retried,
    and `error` carries the exception's class name — never its message,
    which can contain model output or a dataset column name.
    """

    id: UUID
    investigation_id: UUID
    node: str
    kind: NodeKind
    status: AgentRunStatus
    duration_ms: int
    started_at: datetime
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None
    error: str | None = None
    correlation_id: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# The allow-list of audited actions. A Literal rather than a DB CHECK: unlike
# a job type, an action is never read back to decide what code runs, so a new
# one should cost a line here, not a migration.
AuditAction = Literal[
    "auth.register",
    "auth.login",
    "auth.refresh_reuse_detected",
    "dataset.upload",
    "dataset.upload_version",
    "investigation.create",
    "plan.approve",
    "plan.reject",
    "plan.revise",
    "project.update",
    "project.delete",
    "execution.cancel",
]
AuditResult = Literal["SUCCESS", "DENIED"]


@dataclass(frozen=True)
class AuditEntry:
    """Who did what, to which resource, with what result (`CONTEXT.md` §87).

    `details` must never hold a secret — no password, no token, no hash of
    either. It is for the facts a reviewer needs to read the row cold, like
    which version number an upload became or why a denial happened.
    """

    id: UUID
    action: AuditAction
    resource_type: str
    result: AuditResult
    actor_user_id: UUID | None = None
    resource_id: UUID | None = None
    correlation_id: str | None = None
    details: dict[str, Any] | None = None
