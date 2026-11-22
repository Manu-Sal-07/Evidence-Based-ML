"""The audit trail: who did what, to which resource, with what result.

`threat-model.md` B2's Repudiation row — "append-only `audit_logs` for every
state-changing action, including denials" — and `CONTEXT.md` §87.

**Two write paths, because success and denial have opposite transaction
needs.**

A SUCCESS row is staged in the *caller's* transaction and commits with the
change it describes. That is the outbox argument `get_dataset_service`
already makes for jobs: written after the commit, a crash between the two
leaves a real action with no record — the one case a repudiation control
exists for. Written in the same transaction, the action and its record are
one fact.

A DENIED row has no change to ride with — the request is about to fail, and
anything else it staged must not survive. So `deny()` rolls the caller's
transaction back, stages the denial alone, commits it, and only then does
the caller raise. It is the same move `AuthService.refresh` makes for a
revoked token family: the consequence of the failure must outlive the failed
request.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from app.domain.entities import AuditAction, AuditEntry, AuditResult
from app.domain.ids import new_id
from app.domain.repositories import AuditLogRepository, UnitOfWork


class AuditTrail:
    """Bound to one request: its repository, its transaction, its correlation id.

    The correlation id is passed in by the API's dependency wiring rather
    than read from the logging contextvar here, so the application layer
    keeps no hidden dependency on how the request was logged.
    """

    def __init__(
        self,
        *,
        entries: AuditLogRepository,
        uow: UnitOfWork,
        correlation_id: str | None,
    ) -> None:
        self._entries = entries
        self._uow = uow
        self._correlation_id = correlation_id

    def record(
        self,
        action: AuditAction,
        *,
        resource_type: str,
        actor_user_id: UUID | None,
        resource_id: UUID | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Stage a SUCCESS row. Durable only when the caller commits."""
        self._stage(action, "SUCCESS", resource_type, actor_user_id, resource_id, details)

    def deny(
        self,
        action: AuditAction,
        *,
        resource_type: str,
        actor_user_id: UUID | None,
        resource_id: UUID | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Commit a DENIED row now, discarding anything else the caller staged.

        The caller raises afterwards. Rolling back first is not paranoia: a
        denial found halfway through a method must not commit the first half
        alongside its own record.
        """
        self._uow.rollback()
        self._stage(action, "DENIED", resource_type, actor_user_id, resource_id, details)
        self._uow.commit()

    def _stage(
        self,
        action: AuditAction,
        result: AuditResult,
        resource_type: str,
        actor_user_id: UUID | None,
        resource_id: UUID | None,
        details: dict[str, Any] | None,
    ) -> None:
        self._entries.add(
            AuditEntry(
                id=new_id(),
                action=action,
                resource_type=resource_type,
                result=result,
                actor_user_id=actor_user_id,
                resource_id=resource_id,
                correlation_id=self._correlation_id,
                details=details or {},
            )
        )
