"""`application/audit.py`: the order of operations is the whole design.

A SUCCESS row must ride the caller's transaction; a DENIED row must survive
the caller's failure without carrying anything else the caller staged. Both
are properties of *when* commit and rollback happen relative to the insert,
so these tests record the sequence against in-memory fakes.
"""

from __future__ import annotations

from uuid import uuid4

from app.application.audit import AuditTrail
from app.domain.entities import AuditEntry


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.entries: list[AuditEntry] = []

    def add(self, entry: AuditEntry) -> None:
        self.calls.append(f"add:{entry.result}")
        self.entries.append(entry)

    def commit(self) -> None:
        self.calls.append("commit")

    def rollback(self) -> None:
        self.calls.append("rollback")


def _trail(recorder: _Recorder, correlation_id: str | None = "req-1") -> AuditTrail:
    return AuditTrail(entries=recorder, uow=recorder, correlation_id=correlation_id)


def test_a_success_is_staged_and_left_for_the_caller_to_commit() -> None:
    """Committing here would split the action and its record into two
    transactions — the dual write the whole design exists to avoid."""
    recorder = _Recorder()
    _trail(recorder).record("plan.approve", resource_type="plan_version", actor_user_id=uuid4())
    assert recorder.calls == ["add:SUCCESS"]


def test_a_denial_rolls_back_first_then_commits_only_itself() -> None:
    """Rollback before the insert, commit after: whatever the failing method
    staged before discovering the denial must not ride along with it."""
    recorder = _Recorder()
    _trail(recorder).deny("plan.approve", resource_type="plan_version", actor_user_id=uuid4())
    assert recorder.calls == ["rollback", "add:DENIED", "commit"]


def test_every_entry_carries_the_requests_correlation_id() -> None:
    recorder = _Recorder()
    trail = _trail(recorder, correlation_id="abc123")
    trail.record("auth.register", resource_type="user", actor_user_id=None)
    trail.deny("auth.login", resource_type="user", actor_user_id=None)
    assert {entry.correlation_id for entry in recorder.entries} == {"abc123"}


def test_details_default_to_an_empty_object_not_null() -> None:
    """The column is `NOT NULL DEFAULT '{}'`; sending None would be a
    constraint violation discovered at commit, far from its cause."""
    recorder = _Recorder()
    _trail(recorder).record("auth.register", resource_type="user", actor_user_id=None)
    assert recorder.entries[0].details == {}
