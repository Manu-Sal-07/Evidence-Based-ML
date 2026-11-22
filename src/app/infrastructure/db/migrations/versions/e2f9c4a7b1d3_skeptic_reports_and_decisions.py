"""Skeptic reports and decisions

Revision ID: e2f9c4a7b1d3
Revises: c1e7a90b3d64
Create Date: 2026-09-18

`data-model.md` §3.6. Two tables, and the traffic between them is
deliberately one-directional: `skeptic_reports` can hold several rows per
investigation (one per execution — a plan can be revised up to twice, and
each attempt gets trained and judged again), while `decisions` is unique per
investigation, because there is exactly one final answer even when it took
three tries to reach it.

**One column extends §3.6 as written**, for the idempotency reason every
prior week's extension has been: `skeptic_reports.execution_id` is `UNIQUE`.
`skeptic` sits in the same graph run as `execute_plan` and `collect_evidence`
(`hld.md` §4.3), so a worker that dies after writing the report but before
the checkpoint commits gets the node replayed on redelivery (ADR-004's
at-least-once queue). Without the constraint, a redelivered `skeptic` node
would write a second report for the same execution and `application/skeptic.py`
would have two verdicts to choose between for a decision that must be
singular.

**No `project_id` on either table**, unlike `evidence` and `claims` in the
previous migration. Those two carry a denormalised `project_id` because
`evidence` is read directly, at volume, by an endpoint that lists it — the
composite FK is what lets that read authorize in one indexed lookup instead
of a join. Neither table here is read that way: both are read one row (or a
handful) at a time by investigation id, so authorizing through
`investigations.project_id` with a plain join costs nothing extra and a
denormalised column would exist for a query nobody runs.

**`decisions.cited_evidence` is a `UUID[]`, not a join table**, and that is
the one place in this schema an array is the right call rather than the
wrong one `claim_evidence` avoided in week 10. The difference is what the
array is *for*: `claim_evidence` models a relationship with its own
attribute (which relation, at what weight) that other code needs to query
from the evidence side — "what else does this evidence bear on?" — so it
earned a table. `cited_evidence` is a flat citation list belonging to exactly
one row, nothing ever queries it from the evidence side, and a UUID array
column is the ordinary, correct shape for that.

**It cannot be a foreign key**, because Postgres has no way to constrain
"every element of this array must exist in another table's primary key"
without a trigger, and a trigger for one array column would be new
machinery for a guarantee the application already has to provide anyway:
`application/decision.py` validates every cited id against the investigation's
own evidence *before* the row is written, in the same transaction, and a
write with an invalid id never reaches this table at all. CONTEXT.md §16's
guardrail — "an LLM that cites evidence which does not exist fails the
write" — is enforced in Python for the same reason `model_key` is resolved
through a factory rather than `importlib`: the database constraint that
would express it does not exist, so the code has to be the constraint.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "e2f9c4a7b1d3"
down_revision: str | Sequence[str] | None = "c1e7a90b3d64"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "skeptic_reports",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "investigation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("investigations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "execution_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("executions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("verdict", sa.Text(), nullable=False),
        # `[{check, code, severity, message, evidence_id, detail}, ...]` — the
        # `SkepticFinding` list, embedded rather than relational. Unlike
        # `evidence`, a finding here has no independent existence: it is this
        # report's working, not a citable fact another claim could point at.
        # If that ever needs to change, week 10's `evidence` table is exactly
        # the shape it would move into.
        sa.Column("findings", postgresql.JSONB(), nullable=False),
        # LLM prose only, and nullable on purpose: the verdict and findings
        # are already final by the time narration is attempted, so a total
        # LLM outage costs this column and nothing else. `application/skeptic.py`
        # writes the report either way.
        sa.Column("narrative", sa.Text()),
        # Which build of `decide_verdict` produced this row. `data-model.md`
        # §3.6: "a verdict from six weeks ago can be re-derived from its
        # findings using the rules that were actually in force at the time."
        sa.Column("policy_version", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "verdict IN ('SUPPORTED','WEAKLY_SUPPORTED','UNSUPPORTED','CONTRADICTED')",
            name="skeptic_reports_verdict_check",
        ),
        sa.UniqueConstraint("execution_id", name="skeptic_reports_execution_uq"),
    )
    op.create_index(
        "skeptic_reports_investigation_idx", "skeptic_reports", ["investigation_id", "created_at"]
    )

    op.create_table(
        "decisions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "investigation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("investigations.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        # Deterministic, always — derived from the verdict and the plan that
        # earned it, never from the LLM. `model_key` (or a fixed sentinel
        # meaning "keep the baseline") is the kind of thing the prime
        # directive means by "deterministic code decides"; the model is not
        # asked to choose it and could not override it if it tried, because
        # nothing here parses a recommendation out of an LLM response.
        sa.Column("recommendation", sa.Text(), nullable=False),
        # Also deterministic, mapped straight from the verdict
        # (SUPPORTED->high, WEAKLY_SUPPORTED->medium, everything else->low).
        # `hld.md` §4.3 lists `decide` as "deterministic inputs, LLM
        # narration" — this column and `recommendation` are the deterministic
        # half; `reasoning`, `tradeoffs`, `limitations` and `next_steps` below
        # are the narration.
        sa.Column("confidence", sa.Text(), nullable=False),
        sa.Column("reasoning", sa.Text(), nullable=False),
        sa.Column(
            "tradeoffs", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")
        ),
        sa.Column(
            "limitations", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")
        ),
        sa.Column(
            "next_steps", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")
        ),
        sa.Column(
            "cited_evidence",
            postgresql.ARRAY(postgresql.UUID(as_uuid=True)),
            nullable=False,
            server_default=sa.text("'{}'::uuid[]"),
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "confidence IN ('low','medium','high')", name="decisions_confidence_check"
        ),
    )


def downgrade() -> None:
    op.drop_table("decisions")
    op.drop_index("skeptic_reports_investigation_idx", table_name="skeptic_reports")
    op.drop_table("skeptic_reports")
