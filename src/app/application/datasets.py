"""Dataset upload.

The ordering here is the interesting part, and it is deliberate:

1. validate the claimed extension (cheap, rejects before touching anything)
2. validate the first bytes (rejects a disguised binary after one chunk)
3. stream to object storage, hashing and counting in the same pass
4. write the database rows in **one** transaction

Storage first, then the row. The two can disagree either way, and this is the
direction where disagreement is safe: an object with no row is an orphan
that nothing can reach (ADR-007 — "deleting the row is the source of truth").
A row with no object would be a dataset that exists in the API and 404s in
storage, which is corruption no sweeper could fix.

**The sweeper ADR-007 describes is not built** (found 2026-09-28, recorded in
`01 roadmap.md` §1). Orphans are safe — unreachable, keyed by UUIDs this
server minted — but they accumulate; they are not collected.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import IO
from uuid import UUID

from app.application.audit import AuditTrail
from app.domain.entities import AuditAction, Dataset, DatasetVersion, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.jobs import Job, profile_dataset_job
from app.domain.repositories import (
    DatasetRepository,
    JobRepository,
    ObjectStore,
    ProjectRepository,
    UnitOfWork,
)
from app.security.upload_validation import HEAD_BYTES, validate_extension, validate_head


@dataclass(frozen=True)
class UploadedDataset:
    dataset: Dataset
    version: DatasetVersion
    #: The profiling job enqueued in the same transaction (`hld.md` §4.1).
    #: Returned so the route can hand the caller something to poll, which is
    #: what makes a 202 honest rather than a promise with no receipt.
    profile_job: Job | None = None


class DatasetService:
    def __init__(
        self,
        *,
        datasets: DatasetRepository,
        projects: ProjectRepository,
        object_store: ObjectStore,
        uow: UnitOfWork,
        max_upload_bytes: int,
        # Required, not optional. Week 7 learned this the expensive way: a
        # `PlanService` that took `executions=None` let the API forget to pass
        # it, and approvals committed with nothing to resume into. An optional
        # dependency that silently switches off a business rule is worse than
        # one nobody can forget — and "the upload succeeded but nothing ever
        # profiled it" is exactly that class of bug.
        jobs: JobRepository,
        # Required for the same reason `jobs` is: an upload that silently
        # stopped being audited would fail no test that did not look.
        audit: AuditTrail,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._audit = audit
        self._datasets = datasets
        self._projects = projects
        self._object_store = object_store
        self._jobs = jobs
        self._uow = uow
        self._max_upload_bytes = max_upload_bytes
        self._now = clock or (lambda: datetime.now(UTC))

    def upload(
        self,
        *,
        project_id: UUID,
        user: User,
        filename: str | None,
        stream: IO[bytes],
        name: str | None = None,
    ) -> UploadedDataset:
        # Ownership first, before any work is done on the payload. Resolved
        # the same way as everywhere else: missing and foreign are one
        # outcome, so this never confirms another user's project exists.
        project = self._projects.get(project_id)
        if project is None or project.owner_id != user.id:
            self._audit.deny(
                "dataset.upload",
                resource_type="project",
                actor_user_id=user.id,
                resource_id=project_id,
                details={"reason": "not_found" if project is None else "foreign"},
            )
            raise NotFoundError("project not found")

        validate_extension(filename)

        head = stream.read(HEAD_BYTES)
        validate_head(head)
        # Rewind so the storage pass sees the whole file, including the bytes
        # just inspected.
        stream.seek(0)

        dataset_id = new_id()
        version_id = new_id()
        version_number = 1  # a brand-new dataset always starts at 1
        # The storage key is built entirely from UUIDs we generated — the
        # client's filename never reaches it (§93). A filename of
        # `../../etc/passwd` is therefore just a string in a column.
        #
        # Keyed on `version_id` rather than `version_number`, matching
        # `upload_version` below. This path cannot collide either way, because
        # `dataset_id` is freshly minted on every call — but that safety is
        # implicit, and the day someone routes an upload into an *existing*
        # dataset through here, a version-number-derived key would silently
        # reintroduce the overwrite bug documented in `upload_version`. One
        # scheme, one thing to reason about, one shape for the sweeper.
        key = f"datasets/{project_id}/{dataset_id}/versions/{version_id}/raw.csv"

        stored = self._object_store.put_stream(
            key=key, stream=stream, max_bytes=self._max_upload_bytes
        )

        now = self._now()
        dataset = Dataset(
            id=dataset_id,
            project_id=project_id,
            name=(name or filename or "dataset").strip(),
            created_at=now,
        )
        version = DatasetVersion(
            id=version_id,
            dataset_id=dataset_id,
            version=version_number,
            storage_uri=stored.storage_uri,
            checksum_sha256=stored.checksum_sha256,
            size_bytes=stored.size_bytes,
            created_by=user.id,
            created_at=now,
        )

        # One transaction for all three rows — `hld.md` §4.1, complete at
        # last. A dataset with no version is a half-created object nothing can
        # use; a version with no profiling job is an upload that returns 202
        # and then silently never profiles.
        #
        # **This is the outbox, and it is the whole argument for ADR-004.**
        # With an external broker the enqueue would be a second system, and
        # "commit the rows, then publish the message" can half-succeed in both
        # directions: a dataset nothing will ever profile, or a job for a
        # version that rolled back. Because the queue is a table in the same
        # database, there is no second system and no window — the job becomes
        # visible in the same commit that makes the dataset visible.
        self._datasets.add(dataset)
        self._datasets.add_version(version)
        job = self._jobs.enqueue(profile_dataset_job(dataset_version_id=version.id, now=now))
        self._audit.record(
            "dataset.upload",
            resource_type="dataset_version",
            actor_user_id=user.id,
            resource_id=version.id,
            details={
                "dataset_id": str(dataset.id),
                "checksum_sha256": version.checksum_sha256.hex(),
            },
        )
        self._uow.commit()

        return UploadedDataset(dataset=dataset, version=version, profile_job=job)

    def upload_version(
        self,
        *,
        dataset_id: UUID,
        user: User,
        filename: str | None,
        stream: IO[bytes],
    ) -> UploadedDataset:
        """Add a new version to an existing dataset.

        Versions are immutable and append-only (ADR-007): a new upload never
        overwrites the previous object, it gets its own key. That is what
        makes "which exact bytes produced this number" answerable months
        later.
        """
        dataset = self._owned_dataset(
            dataset_id=dataset_id, user=user, audit_action="dataset.upload_version"
        )

        validate_extension(filename)
        head = stream.read(HEAD_BYTES)
        validate_head(head)
        stream.seek(0)

        # Deliberately read-then-insert, with no lock. Two concurrent uploads
        # can both read the same answer here — the unique index on
        # (dataset_id, version) is what actually arbitrates, and the loser
        # gets a ConflictError from the commit. Taking a lock instead would
        # serialise every upload to a dataset for the whole duration of a
        # 100 MB transfer.
        version_number = self._datasets.next_version_number(dataset_id)

        # The storage key is keyed on this attempt's own UUID, **not** on the
        # version number. That distinction is load-bearing, and getting it
        # wrong was a real bug.
        #
        # `version_number` is exactly the value two racing uploads agree on —
        # that is the whole point of the unlocked read above. Building the key
        # from it meant both racers wrote to the *same* object, and S3 is
        # last-write-wins:
        #
        #   T1  A reads next_version = 2
        #   T2  B reads next_version = 2
        #   T1  A PUTs bytes_A -> .../2/raw.csv
        #   T2  B PUTs bytes_B -> .../2/raw.csv        (overwrites A)
        #   T1  A INSERT (version=2, checksum=sha(A))  COMMIT -> 201
        #   T2  B INSERT (version=2, ...)              -> 409
        #
        # The surviving row then claims checksum sha(A) while the object holds
        # bytes_B. No constraint is violated and no sweeper can repair it:
        # content-addressing is silently broken, and "which exact bytes
        # produced this number" has a wrong answer that looks right.
        #
        # A UUID we minted for this attempt collides with nothing, so the
        # loser's bytes land somewhere else entirely and become an ordinary
        # orphan — the failure ADR-007 chose. (Its reconciliation job is not
        # built yet; see the module docstring.)
        version_id = new_id()
        key = f"datasets/{dataset.project_id}/{dataset_id}/versions/{version_id}/raw.csv"

        stored = self._object_store.put_stream(
            key=key, stream=stream, max_bytes=self._max_upload_bytes
        )

        version = DatasetVersion(
            id=version_id,
            dataset_id=dataset_id,
            version=version_number,
            storage_uri=stored.storage_uri,
            checksum_sha256=stored.checksum_sha256,
            size_bytes=stored.size_bytes,
            created_by=user.id,
            created_at=self._now(),
        )
        # Same transaction, same reason as `upload`. A new version of an
        # existing dataset is profiled exactly like a first one — the
        # profiling job is keyed on the *version*, which is content-addressed
        # and immutable, so re-uploading identical bytes cannot produce two.
        self._datasets.add_version(version)
        job = self._jobs.enqueue(
            profile_dataset_job(dataset_version_id=version.id, now=version.created_at)
        )
        self._audit.record(
            "dataset.upload_version",
            resource_type="dataset_version",
            actor_user_id=user.id,
            resource_id=version.id,
            details={
                "dataset_id": str(dataset_id),
                "version": version_number,
                "checksum_sha256": version.checksum_sha256.hex(),
            },
        )
        self._uow.commit()

        return UploadedDataset(dataset=dataset, version=version, profile_job=job)

    def get_owned_dataset(self, *, dataset_id: UUID, user: User) -> Dataset:
        return self._owned_dataset(dataset_id=dataset_id, user=user)

    def _owned_dataset(
        self, *, dataset_id: UUID, user: User, audit_action: AuditAction | None = None
    ) -> Dataset:
        """Resolve a dataset through its project's owner.

        Same shape as every other ownership check: missing and foreign
        collapse to one outcome, so this never confirms that someone else's
        dataset exists.

        `audit_action` is set only by state-changing callers. A refused read
        is not audited — `threat-model.md` asks for "every state-changing
        action, including denials", and auditing every 404 on a GET would
        bury the refusals that matter under the ones that do not.
        """
        dataset = self._datasets.get(dataset_id)
        project = self._projects.get(dataset.project_id) if dataset is not None else None
        if dataset is None or project is None or project.owner_id != user.id:
            if audit_action is not None:
                self._audit.deny(
                    audit_action,
                    resource_type="dataset",
                    actor_user_id=user.id,
                    resource_id=dataset_id,
                    # For the reviewer, never for the client: the response is
                    # one 404 either way.
                    details={"reason": "not_found" if project is None else "foreign"},
                )
            raise NotFoundError("dataset not found")
        return dataset

    def list_for_project(self, *, project_id: UUID, user: User) -> list[Dataset]:
        project = self._projects.get(project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("project not found")
        return self._datasets.list_for_project(project_id)

    def list_versions(self, *, dataset_id: UUID, user: User) -> list[DatasetVersion]:
        """Every version of one dataset, so a client can find a version's own
        id without it having been the one that just uploaded it — the same
        gap `DatasetVersionResponse.id` closed for the upload response itself,
        for a dataset a caller is now revisiting rather than one it just
        created.
        """
        self._owned_dataset(dataset_id=dataset_id, user=user)
        return self._datasets.list_versions(dataset_id)
