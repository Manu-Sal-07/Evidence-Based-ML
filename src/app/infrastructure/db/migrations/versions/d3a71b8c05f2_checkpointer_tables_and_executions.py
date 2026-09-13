"""LangGraph checkpointer tables and executions

Revision ID: d3a71b8c05f2
Revises: c92d5a1f4e77
Create Date: 2026-09-13

Two unrelated things in one migration because they arrive together in week 7:
the tables LangGraph's `PostgresSaver` reads and writes, and `executions`,
which approval creates.

**Why the checkpointer tables are here at all.** `PostgresSaver.setup()` will
happily create them itself — its DDL is idempotent and it tracks its own
schema version in `checkpoint_migrations`. We do not let it, in production.
Three reasons, and the third is the one that decided it:

1. "The schema is exactly what Alembic says" stays true. A fresh database is
   one `alembic upgrade head`, with nothing else to remember.
2. The application does not need `CREATE TABLE` privileges at runtime — the
   same argument that gated `ensure_bucket()` to local-only in week 3. An app
   that builds its own infrastructure at boot is doing so with permissions it
   should not hold.
3. A LangGraph upgrade would otherwise change the production schema on the
   next deploy, silently, at process start. That is a migration nobody wrote
   and nobody reviewed.

The cost is real and worth stating: this DDL is **copied** from
`PostgresSaver.MIGRATIONS`, so a LangGraph upgrade that changes the
checkpointer schema needs a matching Alembic revision written by hand.
`test_checkpointer_schema_has_not_drifted` compares what the library expects
against what this migration created, so the upgrade fails a test rather than
failing in production.

`checkpoint_migrations` is seeded to the version this DDL corresponds to, so
the library's view of the schema matches reality and `setup()` is a no-op if
it is ever called (as it is, deliberately, in tests).

Measured, because the first version of this note overstated it: with the seed
removed, `setup()` against an Alembic-built database **still succeeds**. Every
statement in `PostgresSaver.MIGRATIONS` is guarded — `CREATE TABLE IF NOT
EXISTS`, `ADD COLUMN IF NOT EXISTS`, `CREATE INDEX ... IF NOT EXISTS` — so
re-running all ten steps is harmless and simply re-seeds the table. The seed
therefore avoids redundant DDL rather than preventing a failure. **What
actually protects production is `run_setup=False`**, not this row.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "d3a71b8c05f2"
down_revision: str | Sequence[str] | None = "c92d5a1f4e77"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# The number of entries in `PostgresSaver.MIGRATIONS` this DDL reproduces.
# Seeded into `checkpoint_migrations` so the library considers itself current.
# The drift test asserts this still matches the installed version.
CHECKPOINTER_SCHEMA_VERSION = 10


def upgrade() -> None:
    # --- LangGraph checkpointer ----------------------------------------------
    # Transcribed from langgraph.checkpoint.postgres.PostgresSaver.MIGRATIONS.
    # Written as raw SQL rather than `op.create_table` on purpose: this is a
    # copy of someone else's schema, and keeping it textually close to the
    # original is what makes a future diff against it readable.
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS checkpoint_migrations (
            v INTEGER PRIMARY KEY
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            parent_checkpoint_id TEXT,
            type TEXT,
            checkpoint JSONB NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}',
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS checkpoint_blobs (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            channel TEXT NOT NULL,
            version TEXT NOT NULL,
            type TEXT NOT NULL,
            blob BYTEA,
            PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
        );
        """
    )
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS checkpoint_writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL DEFAULT '',
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            type TEXT,
            blob BYTEA,
            task_path TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        );
        """
    )
    # The library creates these CONCURRENTLY, which cannot run inside a
    # transaction. Alembic wraps each migration in one, so they are created
    # normally here — a table-level lock on an empty table costs nothing, and
    # a migration that cannot be rolled back is a worse trade.
    op.execute("CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id)")
    op.execute(
        "CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id)"
    )
    op.execute(
        f"INSERT INTO checkpoint_migrations (v) "
        f"SELECT generate_series(0, {CHECKPOINTER_SCHEMA_VERSION - 1}) "
        f"ON CONFLICT DO NOTHING"
    )

    # --- executions -----------------------------------------------------------
    op.create_table(
        "executions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("investigation_id", postgresql.UUID(as_uuid=True), nullable=False),
        # No cascade: an execution points at the exact plan version that
        # produced it, and that pointer is evidence. Deleting the plan is
        # refused rather than quietly orphaning the record.
        sa.Column(
            "plan_version_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("plan_versions.id"),
            nullable=False,
        ),
        # Denormalised owner, exactly as `data-model.md` labels it: an authz
        # shortcut, cutting a four-hop ownership walk to one indexed read.
        #
        # **A denormalised column is a second source of truth, so the database
        # enforces that the two agree.** The composite foreign key below points
        # at `investigations (id, project_id)`, which makes it impossible to
        # insert an execution whose `investigation_id` belongs to project A
        # while its `project_id` claims project B. Without it, one bad INSERT
        # anywhere would hand project B's owner access to project A's run —
        # a cross-project IDOR created by the optimisation itself.
        #
        # This was missed on the first pass: the table shipped with two
        # independent foreign keys and nothing tying them together, which is
        # precisely the failure week 2 added `projects (id, owner_id)` to
        # prevent. Caught in the week-7 learning loop.
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'CREATED'")),
        # Unique, so approving the same plan version twice cannot produce two
        # executions. The database is the arbiter; week 8's queue relies on
        # exactly this when it redelivers a job.
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column("error_detail", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("idempotency_key", name="executions_idempotency_uq"),
        # The composite FK. ON DELETE CASCADE travels with it, replacing the
        # single-column key this used to have.
        sa.ForeignKeyConstraint(
            ["investigation_id", "project_id"],
            ["investigations.id", "investigations.project_id"],
            name="executions_investigation_project_fk",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "status IN ('CREATED','QUEUED','RUNNING','VALIDATING','COMPLETED',"
            "'FAILED','CANCEL_REQUESTED','CANCELLED')",
            name="executions_status_check",
        ),
        # A finished execution must have started. Cheap, and it makes a
        # duration computed from these columns impossible to get backwards.
        sa.CheckConstraint(
            "finished_at IS NULL OR started_at IS NOT NULL",
            name="executions_timing_check",
        ),
    )
    op.create_index("executions_investigation_idx", "executions", ["investigation_id"])
    op.create_index("executions_project_idx", "executions", ["project_id", "status"])


def downgrade() -> None:
    op.drop_index("executions_project_idx", table_name="executions")
    op.drop_index("executions_investigation_idx", table_name="executions")
    op.drop_table("executions")

    op.execute("DROP TABLE IF EXISTS checkpoint_writes")
    op.execute("DROP TABLE IF EXISTS checkpoint_blobs")
    op.execute("DROP TABLE IF EXISTS checkpoints")
    op.execute("DROP TABLE IF EXISTS checkpoint_migrations")
