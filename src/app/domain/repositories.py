"""Repository and unit-of-work ports.

`Protocol` rather than ABC: the infrastructure adapters don't inherit from
anything, so nothing in `infrastructure/` needs to import `domain/` merely to
satisfy a base class, and a test double is any object with the right shape.

Only the methods that have a caller today are declared. A port with
speculative methods is an interface nobody has validated.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import IO, Any, Protocol
from uuid import UUID

from app.domain.entities import (
    Dataset,
    DatasetFinding,
    DatasetProfile,
    DatasetVersion,
    Execution,
    Investigation,
    Plan,
    PlanVersion,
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

    def list_for_investigation(self, investigation_id: UUID) -> list[Execution]: ...
