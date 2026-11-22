"""Allow the detect_leakage job type

Week 12.5. `jobs_type_check` is an allow-list enforced in the database as
well as in Python (`domain/jobs.py::JOB_TYPES`), per CLAUDE.md §6's rule that
a bad state is better made unrepresentable than checked. Adding a fourth job
type therefore needs both edited, and the constraint is what caught it: the
first run of the new wiring failed with `CheckViolation` on
`jobs_type_check`, which is exactly the failure that rule exists to produce —
loudly, at the write, rather than as a job nothing can handle being claimed
and retried until it dies.

Revision ID: f3b81d0c92a5
Revises: e2f9c4a7b1d3
"""

from __future__ import annotations

from alembic import op

revision = "f3b81d0c92a5"
down_revision = "e2f9c4a7b1d3"
branch_labels = None
depends_on = None

_OLD = "type IN ('profile_dataset','run_investigation','resume_investigation')"
_NEW = "type IN ('profile_dataset','detect_leakage','run_investigation','resume_investigation')"


def upgrade() -> None:
    op.drop_constraint("jobs_type_check", "jobs", type_="check")
    op.create_check_constraint("jobs_type_check", "jobs", _NEW)


def downgrade() -> None:
    # Any `detect_leakage` row would violate the narrower constraint, so they
    # are removed first. Safe in the direction that matters: a queued
    # detection that disappears leaves its investigation un-run, which is
    # visible, rather than leaving a row the schema forbids.
    op.execute("DELETE FROM jobs WHERE type = 'detect_leakage'")
    op.drop_constraint("jobs_type_check", "jobs", type_="check")
    op.create_check_constraint("jobs_type_check", "jobs", _OLD)
