"""Dataset upload.

The ordering here is the interesting part, and it is deliberate:

1. validate the claimed extension (cheap, rejects before touching anything)
2. validate the first bytes (rejects a disguised binary after one chunk)
3. stream to object storage, hashing and counting in the same pass
4. write the database rows in **one** transaction

Storage first, then the row. The two can disagree either way, and this is the
direction where disagreement is safe: an object with no row is an orphan that
the reconciliation job sweeps (ADR-007 — "deleting the row is the source of
truth"). A row with no object would be a dataset that exists in the API and
404s in storage, which is corruption a sweeper cannot fix.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import IO
from uuid import UUID

from app.domain.entities import Dataset, DatasetVersion, User
from app.domain.errors import NotFoundError
from app.domain.ids import new_id
from app.domain.repositories import (
    DatasetRepository,
    ObjectStore,
    ProjectRepository,
    UnitOfWork,
)
from app.security.upload_validation import HEAD_BYTES, validate_extension, validate_head


@dataclass(frozen=True)
class UploadedDataset:
    dataset: Dataset
    version: DatasetVersion


class DatasetService:
    def __init__(
        self,
        *,
        datasets: DatasetRepository,
        projects: ProjectRepository,
        object_store: ObjectStore,
        uow: UnitOfWork,
        max_upload_bytes: int,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._datasets = datasets
        self._projects = projects
        self._object_store = object_store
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
            raise NotFoundError("project not found")

        validate_extension(filename)

        head = stream.read(HEAD_BYTES)
        validate_head(head)
        # Rewind so the storage pass sees the whole file, including the bytes
        # just inspected.
        stream.seek(0)

        dataset_id = new_id()
        version_number = 1
        # The storage key is built entirely from UUIDs we generated — the
        # client's filename never reaches it (§93). A filename of
        # `../../etc/passwd` is therefore just a string in a column.
        key = f"datasets/{project_id}/{dataset_id}/{version_number}/raw.csv"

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
            id=new_id(),
            dataset_id=dataset_id,
            version=version_number,
            storage_uri=stored.storage_uri,
            checksum_sha256=stored.checksum_sha256,
            size_bytes=stored.size_bytes,
            created_by=user.id,
            created_at=now,
        )

        # One transaction for both rows. A dataset with no version is a
        # half-created object nothing can use, so the two are written
        # together or not at all — the same reason hld.md §4.1 puts the
        # dataset, its version and (later) its profiling job in a single
        # transaction.
        self._datasets.add(dataset)
        self._datasets.add_version(version)
        self._uow.commit()

        return UploadedDataset(dataset=dataset, version=version)

    def list_for_project(self, *, project_id: UUID, user: User) -> list[Dataset]:
        project = self._projects.get(project_id)
        if project is None or project.owner_id != user.id:
            raise NotFoundError("project not found")
        return self._datasets.list_for_project(project_id)
