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
