"""agent_runs and audit_logs

Week 14 (`01 roadmap.md` §5). Two of the three tables `CONTEXT.md` §51 lists
as core and that never existed. The third, `tool_calls`, is deliberately
still absent: there is no general tool-calling layer, so it would be a table
nothing writes.

`data-model.md` §3.8 specified both; three columns changed on the way here,
and the doc is corrected to match:

- **`agent_runs.cost_usd` is gone.** Tokens are a measured fact the provider
  returns. A dollar figure is a display-time multiplication by a rate that
  changes without notice — persisting it would store a derived number as if
  it were an observation, which is exactly the class of unfalsifiable figure
  this product exists to refuse. `api/routes/agent_runs.py` does the
  multiplication, from configuration, at read time.
- **`BUDGET_EXCEEDED` is not an allowed status.** No budget enforcement
  exists, and a status value nothing writes is a promise in a CHECK clause.
- **`audit_logs.ip` is replaced by `correlation_id`.** Behind Caddy,
  `request.client.host` is Caddy's own address: every row would carry the
  same wrong IP, which is worse than none. `correlation_id` joins a row to
  the structured logs for the same request, which is what `CONTEXT.md` §87
  actually asks for.

**`agent_runs_deterministic_has_no_tokens`** is the interesting constraint.
`hld.md`'s node table labels every node LLM or DETERMINISTIC, and until now
that label was a docstring. With this CHECK, a node declared DETERMINISTIC
that ever reaches a model cannot record the fact — the insert fails loudly
rather than filing a model call under a label that says there was none.

**`audit_logs` is append-only in the database, not by convention.** A BEFORE
UPDATE/DELETE row trigger and a BEFORE TRUNCATE statement trigger both raise.
Stated honestly: the application connects as the table owner, which can drop
a trigger, so this defends against application bugs and ORM accidents, not
against a stolen database credential — that would need a separate role with
INSERT-only grants, recorded as residual risk in `threat-model.md`.

Revision ID: d7a2e5f1c083
Revises: cc7bde459453
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d7a2e5f1c083"
down_revision = "cc7bde459453"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "agent_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "investigation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("investigations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("node", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        # The model the provider reported, not the tier we asked for. NULL for
        # a node that made no call.
        sa.Column("model", sa.Text()),
        sa.Column("llm_calls", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        # The node's own error code (`PLANNER_REJECTED`, `LLM_UNAVAILABLE`) or
        # an exception class name — never a message, which can carry model
        # output or a dataset column name.
        sa.Column("error", sa.Text()),
        sa.Column("correlation_id", sa.Text()),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("kind IN ('LLM','DETERMINISTIC')", name="agent_runs_kind_check"),
        sa.CheckConstraint("status IN ('OK','FAILED','ERROR')", name="agent_runs_status_check"),
        sa.CheckConstraint(
            "llm_calls >= 0 AND prompt_tokens >= 0 AND completion_tokens >= 0 AND duration_ms >= 0",
            name="agent_runs_non_negative_check",
        ),
        sa.CheckConstraint(
            "kind = 'LLM' OR (llm_calls = 0 AND prompt_tokens = 0 AND completion_tokens = 0)",
            name="agent_runs_deterministic_has_no_tokens",
        ),
    )
    # The one query this table serves: every step of one investigation, in
    # the order it happened.
    op.create_index(
        "agent_runs_investigation_idx", "agent_runs", ["investigation_id", "started_at"]
    )

    op.create_table(
        "audit_logs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        # Nullable: a failed login for an email with no account has no actor.
        # No ON DELETE: an audit row must never be removed as a side effect of
        # something else being removed.
        sa.Column("actor_user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id")),
        sa.Column("action", sa.Text(), nullable=False),
        sa.Column("resource_type", sa.Text(), nullable=False),
        # Polymorphic, so no FK — and an audit row must outlive its resource.
        sa.Column("resource_id", postgresql.UUID(as_uuid=True)),
        sa.Column("result", sa.Text(), nullable=False),
        sa.Column("correlation_id", sa.Text()),
        sa.Column(
            "metadata",
            postgresql.JSONB(),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("result IN ('SUCCESS','DENIED')", name="audit_logs_result_check"),
    )
    op.create_index(
        "audit_logs_actor_idx",
        "audit_logs",
        ["actor_user_id", sa.text("created_at DESC")],
    )
    op.create_index(
        "audit_logs_resource_idx",
        "audit_logs",
        ["resource_type", "resource_id", sa.text("created_at DESC")],
    )

    op.execute(
        """
        CREATE FUNCTION forbid_audit_log_mutation() RETURNS TRIGGER AS $$
        BEGIN
            RAISE EXCEPTION 'audit_logs is append-only (% refused)', TG_OP
                USING ERRCODE = 'check_violation';
        END;
        $$ LANGUAGE plpgsql
        """
    )
    op.execute(
        "CREATE TRIGGER audit_logs_append_only BEFORE UPDATE OR DELETE ON audit_logs "
        "FOR EACH ROW EXECUTE FUNCTION forbid_audit_log_mutation()"
    )
    # Row triggers do not fire on TRUNCATE; without this one, the cheapest
    # way to empty the table would also be the one the guard never sees.
    op.execute(
        "CREATE TRIGGER audit_logs_no_truncate BEFORE TRUNCATE ON audit_logs "
        "FOR EACH STATEMENT EXECUTE FUNCTION forbid_audit_log_mutation()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS audit_logs_no_truncate ON audit_logs")
    op.execute("DROP TRIGGER IF EXISTS audit_logs_append_only ON audit_logs")
    op.execute("DROP FUNCTION IF EXISTS forbid_audit_log_mutation()")
    op.drop_index("audit_logs_resource_idx", table_name="audit_logs")
    op.drop_index("audit_logs_actor_idx", table_name="audit_logs")
    op.drop_table("audit_logs")
    op.drop_index("agent_runs_investigation_idx", table_name="agent_runs")
    op.drop_table("agent_runs")
