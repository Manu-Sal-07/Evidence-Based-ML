"""human-initiated plan revisions

Week 13, "Engineer Override" (`01 roadmap.md` §4). Two schema changes, both in
service of the same rule: a human's own revision budget is not the Skeptic's.

**`investigations.human_revision_count`, not a reuse of `revision_count`.**
D3: "`MAX_REVISIONS = 2` exists to stop an LLM retry loop. It is not a ration
on human judgement." `revision_count` is driven from exactly one place —
`agents/graph.py`'s bounded loop, checked in Python before the DB constraint
is ever consulted (`state.revision_count < nodes.MAX_REVISIONS`) — and giving
a human's request the same counter would mean an automatic Skeptic revision
and a human's own request draw from one shared, unrelated budget. The new
column gets its own CHECK for the same reason `revision_count`'s does:
`data-model.md`'s argument that an agent loop bounded only in Python is
bounded only until a bug removes the bound applies just as much to a human
retrying the same request from two open tabs.

**`revise_plan` joins the job-type allow-list.** `f3b81d0c92a5` already
established the pattern (and the reason) for this exact statement: a job
`type` is a string read back out of a database row, so it is allow-listed at
the write, not only in `domain/jobs.py::JOB_TYPES`.

Revision ID: cc7bde459453
Revises: f3b81d0c92a5
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "cc7bde459453"
down_revision = "f3b81d0c92a5"
branch_labels = None
depends_on = None

_OLD_JOB_TYPES = (
    "type IN ('profile_dataset','detect_leakage','run_investigation','resume_investigation')"
)
_NEW_JOB_TYPES = (
    "type IN ('profile_dataset','detect_leakage','run_investigation',"
    "'resume_investigation','revise_plan')"
)


def upgrade() -> None:
    op.add_column(
        "investigations",
        sa.Column(
            "human_revision_count", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
    )
    op.create_check_constraint(
        "investigations_human_revision_count_check",
        "investigations",
        "human_revision_count >= 0 AND human_revision_count <= 2",
    )

    op.drop_constraint("jobs_type_check", "jobs", type_="check")
    op.create_check_constraint("jobs_type_check", "jobs", _NEW_JOB_TYPES)


def downgrade() -> None:
    op.execute("DELETE FROM jobs WHERE type = 'revise_plan'")
    op.drop_constraint("jobs_type_check", "jobs", type_="check")
    op.create_check_constraint("jobs_type_check", "jobs", _OLD_JOB_TYPES)

    op.drop_constraint("investigations_human_revision_count_check", "investigations", type_="check")
    op.drop_column("investigations", "human_revision_count")
