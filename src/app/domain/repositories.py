"""Repository and unit-of-work ports.

`Protocol` rather than ABC: the infrastructure adapters don't inherit from
anything, so nothing in `infrastructure/` needs to import `domain/` merely to
satisfy a base class, and a test double is any object with the right shape.

Only the methods that have a caller today are declared. A port with
speculative methods is an interface nobody has validated.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import IO, Any, Protocol
from uuid import UUID

from app.domain.entities import (
    AgentRun,
    AuditEntry,
    Claim,
    ClaimEvidence,
    Dataset,
    DatasetFinding,
    DatasetProfile,
    DatasetVersion,
    Decision,
    Evidence,
    Execution,
    Experiment,
    ExperimentRun,
    Investigation,
    Metric,
    Plan,
    PlanVersion,
    Project,
    RefreshToken,
    SkepticReport,
    StoredObject,
    User,
)
from app.domain.jobs import Job, LeaseState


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

    def update(
        self, project_id: UUID, *, name: str | None = None, description: str | None = None
    ) -> None:
        """Set only the fields the caller passed. `None` means "leave alone"
        for both — including `description`, so v1's `PATCH` cannot clear a
        description back to null, only overwrite it with a new value (an
        empty string is a real value and works). Stated here rather than
        silently: the distinction between "omitted" and "sent as null" needs
        a sentinel in the DTO that `UpdateProjectRequest` does not have yet.
        """
        ...

    def delete(self, project_id: UUID, *, deleted_at: datetime) -> None:
        """Soft delete: `deleted_at = :deleted_at`, nothing cascades.

        `datasets`, `investigations` and everything under them keep their
        `ON DELETE CASCADE` FK to `projects` — that stays true, and stays
        untriggered, because this never issues a `DELETE`. Every read this
        codebase has already filters `deleted_at IS NULL`
        (`projects_owner_idx` and `datasets_project_idx` are *partial*
        indexes built on that predicate, since week 2/3) — the column and
        its index existed for two sessions with no writer. This is that
        writer. A caller cannot un-delete through this port; there is no
        product reason to yet, and adding one is cheap the day there is.
        """
        ...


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

    def get_version(self, dataset_version_id: UUID) -> DatasetVersion | None: ...

    def list_versions(self, dataset_id: UUID) -> list[DatasetVersion]: ...

    def set_version_shape(
        self, dataset_version_id: UUID, *, row_count: int, column_count: int
    ) -> None:
        """Fill the shape columns profiling discovered.

        The only mutation ever applied to a `dataset_versions` row. It does
        not break immutability in the sense that matters: the bytes, the
        checksum and the storage URI are what "immutable" protects, and this
        writes neither. `row_count`/`column_count` were created NULL in
        migration 0003 precisely because week 3 refused to parse the file.
        """
        ...


class ProfileRepository(Protocol):
    def add_profile(self, profile: DatasetProfile) -> None: ...

    def get_profile(self, dataset_version_id: UUID) -> DatasetProfile | None: ...

    def add_findings(self, findings: list[DatasetFinding]) -> None: ...

    def list_findings(self, dataset_version_id: UUID) -> list[DatasetFinding]: ...

    def delete_findings(self, dataset_version_id: UUID, *, detector: str) -> None:
        """Clear one detector family's findings so a re-run replaces them.

        Needed because `dataset_findings` has no natural unique key to upsert
        on — a version can legitimately hold two findings with the same code
        for different columns. Delete-then-insert inside the same transaction
        as the write keeps the two consistent.

        **Scoped to one detector, deliberately.** A version accumulates
        findings from several sources: the structural profiler on upload, the
        leakage detectors once a target is known, and more later. An unscoped
        delete would mean re-running leakage detection silently destroys the
        profiler's output — data loss that no test of the leakage findings
        themselves would catch.
        """
        ...


class ObjectStore(Protocol):
    """Streams bytes into and out of object storage.

    Both directions stream. There is deliberately no `get_bytes()` returning
    the whole object: a 100 MB dataset read into a `bytes` is a 100 MB
    allocation per concurrent job, which is the same memory-exhaustion
    problem the upload path was carefully written to avoid.
    """

    def put_stream(self, *, key: str, stream: IO[bytes], max_bytes: int) -> StoredObject: ...

    def download_to_file(self, *, key: str, destination: Path) -> None: ...


class InvestigationRepository(Protocol):
    def add(self, investigation: Investigation) -> None: ...

    def get(self, investigation_id: UUID) -> Investigation | None: ...

    def list_for_project(self, project_id: UUID) -> list[Investigation]: ...

    def set_problem_spec(self, investigation_id: UUID, spec: dict[str, Any]) -> None: ...

    def set_status(self, investigation_id: UUID, status: str) -> None: ...

    def increment_revision_count(self, investigation_id: UUID) -> int:
        """Atomically bump `revision_count` and return its new value.

        An UPDATE ... RETURNING rather than read-then-write: two concurrent
        increments must not both read the same starting value and both write
        the same result. `investigations_revision_count_check` (`<= 2`) is
        what actually enforces the bound; this only has to not race it.
        `agents/state.py`'s own `revision_count` is a cache of this column,
        never its authority, for exactly that reason.
        """
        ...

    def increment_human_revision_count(self, investigation_id: UUID) -> int:
        """The same atomic bump, for D3's separate human budget.

        `investigations_human_revision_count_check` (`<= 2`) is what actually
        enforces the bound, exactly as its Skeptic-driven sibling does.
        """
        ...


class PlanRepository(Protocol):
    def add_plan(self, plan: Plan) -> None: ...

    def get_plan(self, plan_id: UUID) -> Plan | None: ...

    def list_plans(self, investigation_id: UUID) -> list[Plan]: ...

    def add_version(self, version: PlanVersion) -> None: ...

    def get_version(self, plan_version_id: UUID) -> PlanVersion | None: ...

    def list_versions(self, plan_id: UUID) -> list[PlanVersion]: ...

    def next_version_number(self, plan_id: UUID) -> int: ...

    def approve(self, plan_version_id: UUID, *, approved_by: UUID, approved_at: datetime) -> None:
        """Mark one version approved.

        Separate from a generic `update` because approval is the one state
        transition with an audit obligation: the approver and the timestamp
        are written in the same statement as the status, so a CHECK constraint
        can make "approved with no approver" unrepresentable.
        """
        ...

    def reject(self, plan_version_id: UUID) -> None: ...

    def supersede_approved(self, plan_id: UUID) -> None:
        """Retire the currently-approved version of a plan.

        APPROVED -> SUPERSEDED is the only transition the immutability trigger
        still permits on an approved row, which is what lets a revision
        replace a plan without ever editing one.
        """
        ...

    def supersede_version(self, plan_version_id: UUID) -> None:
        """Retire one specific version, whatever its current status.

        For a human-requested revision, the version being replaced is
        `PROPOSED` — never approved, so `supersede_approved` (which only ever
        matches an `APPROVED` row) cannot be reused here. Guarded on `status =
        'PROPOSED'` at the SQL layer so a redelivered `revise_plan` job's
        second attempt is a no-op rather than a second write to an
        already-superseded row.
        """
        ...


class ExecutionRepository(Protocol):
    def add(self, execution: Execution) -> None: ...

    def get(self, execution_id: UUID) -> Execution | None: ...

    def get_by_idempotency_key(self, key: str) -> Execution | None:
        """Look up an execution by the key approval derived for it.

        Needed because the unique index is what actually prevents a duplicate,
        and the caller has to be able to find the row that already exists
        after losing that race rather than only learning that it lost.
        """
        ...

    def mark_running(self, execution_id: UUID, *, started_at: datetime) -> None: ...

    def mark_finished(
        self,
        execution_id: UUID,
        *,
        status: str,
        finished_at: datetime,
        error_code: str | None = None,
        error_detail: dict[str, Any] | None = None,
    ) -> None:
        """Close out an execution, successfully or not.

        `error_code` is a stable machine-readable string and `error_detail` a
        document — the same split the HTTP error model uses, for the same
        reason: a client switches on the code, a human reads the detail, and
        neither should have to parse the other.
        """
        ...

    def list_for_investigation(self, investigation_id: UUID) -> list[Execution]: ...

    def mark_cancel_requested(self, execution_id: UUID) -> bool:
        """Flip a non-terminal execution to `CANCEL_REQUESTED`. Did it write?

        Informational, not enforcement — nothing downstream reads this
        column to change what the graph or the sandbox do (`01 roadmap.md`
        15.5). The actual stop signal is the job's own `CANCEL_REQUESTED`,
        checked cooperatively at the top of the next handler attempt
        (`worker/handlers.py`). This column exists so a client polling the
        execution, which has no reason to know a job even exists, sees that
        a cancellation was requested rather than inferring it from silence.
        """
        ...


class JobRepository(Protocol):
    """The queue, expressed as a port (ADR-004).

    Every method here is one statement. That is not a coincidence: a queue
    operation split across two statements is a TOCTOU race in waiting, and the
    whole point of putting the queue in Postgres is that `UPDATE ... WHERE
    status = 'QUEUED'` is atomic against every other worker for free.
    """

    def enqueue(self, job: Job) -> Job:
        """Insert a job, or return the one that already claims its key.

        **Must be `INSERT ... ON CONFLICT (idempotency_key) DO NOTHING`, never
        a `SELECT` followed by an `INSERT`.** Two reasons, and the second one
        is the one that bites.

        First, check-then-insert is a race two concurrent callers will lose:
        both find nothing, both insert, one gets a constraint violation
        anyway. Let the unique index be the arbiter.

        Second, and specific to enqueueing: this runs *inside* the caller's
        transaction — approval's third write (`hld.md` §4.4), alongside the
        plan and the execution. In Postgres, a constraint violation aborts the
        entire transaction, so "catch the duplicate and carry on" is not
        available: the approval would be unrecoverable from that point on.
        `ON CONFLICT DO NOTHING` never raises, so the surrounding transaction
        survives a duplicate enqueue intact.
        """
        ...

    def claim(
        self, *, worker_id: str, lease_seconds: int, types: Sequence[str], now: datetime
    ) -> Job | None:
        """Take the next runnable job, or return None if there is none.

        `SELECT ... FOR UPDATE SKIP LOCKED` inside a CTE, then `UPDATE ...
        RETURNING` — one statement, so there is no window in which a job is
        chosen but not yet claimed.
        """
        ...

    def heartbeat(
        self, job_id: UUID, *, worker_id: str, lease_seconds: int, now: datetime
    ) -> LeaseState:
        """Push the lease forward and report what the row says.

        Returns `LOST` when the row no longer belongs to this worker — the
        reaper decided it was dead and someone else took the job. The caller
        must abandon its work at that point rather than finish and write a
        result, because the other worker is going to write one too.
        """
        ...

    def complete(self, job_id: UUID, *, owner: str | None, now: datetime) -> bool:
        """Mark a job done, if `owner` still holds its lease. Did it write?

        Every terminal write is guarded by ownership, because a worker can
        lose its lease without noticing: pause it long enough and the reaper
        declares it dead, requeues the job, and a second worker claims it. An
        unguarded COMPLETED from the first worker would stamp a terminal
        status over a job another process is actively running.
        """
        ...

    def fail(
        self,
        job_id: UUID,
        *,
        error: str,
        retry_at: datetime | None,
        owner: str | None,
        now: datetime,
    ) -> bool:
        """Record a failure. `retry_at=None` means the budget is spent: DEAD."""
        ...

    def mark_cancelled(self, job_id: UUID, *, owner: str | None, now: datetime) -> bool: ...

    def request_cancellation(self, job_id: UUID, *, now: datetime) -> bool:
        """Ask for a job to stop. Returns whether anything changed.

        A QUEUED job is cancelled outright — it has not started, so there is
        nothing to cooperate with. A RUNNING one moves to CANCEL_REQUESTED and
        the worker learns about it on its next heartbeat. A terminal one is
        left alone.
        """
        ...

    def reap_expired_leases(self, *, now: datetime) -> int:
        """Requeue jobs whose worker stopped heartbeating. Returns how many.

        The counterpart to the lease: this is the only thing standing between
        a `kill -9` and work that never runs. Jobs that have also exhausted
        `max_attempts` go DEAD instead of QUEUED, because a job that reliably
        kills its worker would otherwise be reaped forever.
        """
        ...

    def get(self, job_id: UUID) -> Job | None: ...

    def get_by_idempotency_key(self, key: str) -> Job | None: ...

    def list_for_idempotency_prefix(self, prefix: str) -> list[Job]: ...


class ExperimentRepository(Protocol):
    """Experiments, their folds, and the numbers (`data-model.md` §3.4)."""

    def add_experiment(self, experiment: Experiment) -> None: ...

    def get_by_execution_and_plan(
        self, execution_id: UUID, plan_version_id: UUID
    ) -> Experiment | None:
        """Find the experiment a previous delivery of this job already created.

        The idempotency lookup. `experiments (execution_id, plan_version_id)`
        is unique, so a redelivered resume job that already trained this plan
        must find the existing row rather than attempt a second insert — and,
        more importantly, must not spend another two minutes fitting models to
        produce numbers that already exist.
        """
        ...

    def add_run(self, run: ExperimentRun) -> None: ...

    def add_metrics(self, metrics: list[Metric]) -> None: ...

    def list_experiments(self, execution_id: UUID) -> list[Experiment]: ...

    def list_runs(self, experiment_id: UUID) -> list[ExperimentRun]: ...

    def list_metrics(self, experiment_run_id: UUID) -> list[Metric]: ...


class EvidenceRepository(Protocol):
    """The evidence graph: rows, claims, and the edges between them.

    One port for all three tables rather than three ports, because nothing
    ever writes an edge without writing at least one of its endpoints in the
    same transaction. Splitting them would produce an interface that can only
    be used correctly by knowing about the other two.
    """

    def add_evidence(self, evidence: list[Evidence]) -> None: ...

    def add_claims(self, claims: list[Claim]) -> None: ...

    def link(self, links: list[ClaimEvidence]) -> None:
        """Attach evidence to claims.

        Idempotent by primary key: `(claim_id, evidence_id, relation)` is the
        PK, so a redelivered collection re-inserting the same edge is a
        no-op rather than a duplicate or an error.
        """
        ...

    def list_for_investigation(self, investigation_id: UUID) -> list[Evidence]:
        """Every evidence row for one investigation.

        Also the idempotency check: collection compares the keys it is about
        to write against the keys already here. Paired with the unique
        constraint on `(investigation_id, derivation_key)` — never one without
        the other, because a check alone is a TOCTOU race between two
        concurrent deliveries.
        """
        ...

    def list_claims(self, investigation_id: UUID) -> list[Claim]: ...

    def list_links(self, investigation_id: UUID) -> list[ClaimEvidence]:
        """Every edge in one investigation's graph, in one query.

        Scoped by investigation rather than fetched per claim so rendering the
        graph is two queries and not one per claim — the N+1 that turns a
        readable API into a slow one as soon as an investigation has a dozen
        claims.
        """
        ...


class SkepticReportRepository(Protocol):
    def add(self, report: SkepticReport) -> None: ...

    def get_for_execution(self, execution_id: UUID) -> SkepticReport | None:
        """The idempotency check: a non-`None` result means this execution's
        job already wrote a report, so a redelivered `skeptic` node has
        nothing left to do. Paired with `skeptic_reports_execution_uq` —
        never the check alone, for the same TOCTOU reason every other week's
        idempotency pairing exists.
        """
        ...

    def list_for_investigation(self, investigation_id: UUID) -> list[SkepticReport]:
        """Every attempt, oldest first — a plan can be revised twice, and
        `decide` reads the whole history, not just the last verdict."""
        ...

    def set_narrative(self, report_id: UUID, narrative: str) -> None:
        """Attach the LLM's prose after the fact.

        A separate write from `add` on purpose: the verdict and findings are
        already final and already committed by the time narration is
        attempted, so this call can fail — the model can be unreachable, or
        answer badly — without losing or delaying either of them.
        """
        ...


class DecisionRepository(Protocol):
    def add(self, decision: Decision) -> None: ...

    def get_for_investigation(self, investigation_id: UUID) -> Decision | None:
        """At most one, by construction (`decisions.investigation_id` is
        UNIQUE) — there is exactly one final answer, however many revisions
        it took to reach it."""
        ...


class AgentRunRepository(Protocol):
    def add(self, run: AgentRun) -> None:
        """Append one node execution. Never an upsert — see `AgentRun`."""
        ...

    def list_for_investigation(self, investigation_id: UUID) -> list[AgentRun]:
        """Every node execution, in the order it started."""
        ...


class AuditLogRepository(Protocol):
    def add(self, entry: AuditEntry) -> None:
        """Stage one entry in the caller's transaction.

        Deliberately no update, delete or read: the table is append-only in
        the database (`audit_logs_append_only`), and nothing in the product
        reads it yet — there is no admin role to authorise a reader.
        """
        ...
