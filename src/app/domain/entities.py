"""Domain entities.

Plain frozen dataclasses, not ORM models. The application layer works with
these, so its logic is testable without a database and cannot accidentally
depend on SQLAlchemy behaviour like lazy loading or identity-map caching.
Mapping to and from rows is the infrastructure adapter's job.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

Role = Literal["user", "admin"]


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
