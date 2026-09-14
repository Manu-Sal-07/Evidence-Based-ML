"""The job queue

Revision ID: a4e93c17b508
Revises: d3a71b8c05f2
Create Date: 2026-09-14

`data-model.md` §3.7, with two deliberate departures, both recorded here
rather than left as a surprise to whoever diffs the two.

**1. Two extra statuses: `CANCEL_REQUESTED` and `CANCELLED`.** The spec put
cancellation only on `executions`. That does not work for two of the three job
types: `profile_dataset` produces no execution row at all, so cancelling it
would be a feature that silently does not exist. And a *queued* job must be
cancellable before it starts — by the time a handler could consult an
execution's status, a worker has already claimed the job and begun the work
the user asked not to happen. Cancellation therefore belongs on the job.

**2. A partial unique index rather than a plain one on `idempotency_key`.**
The spec's `CREATE UNIQUE INDEX jobs_idempotency_uq ON jobs (idempotency_key)`
is unique over all time, which makes a key single-use forever. That is right
for `executions` — approving a plan version twice must never produce two runs
— but wrong for a queue: re-profiling a dataset version after a profiler
upgrade, or re-running an investigation the user re-opened, are legitimate and
would be permanently blocked by a COMPLETED row from last month. The index is
therefore partial, covering only jobs that are still live. An enqueue collides
with a job that is pending or running and is ignored; it succeeds once the
previous one has finished. "One *outstanding* job per key" is the invariant
that was actually wanted.

The three indexes are the interesting part of this migration and each exists
for a named query (`data-model.md` §4).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "a4e93c17b508"
down_revision: str | Sequence[str] | None = "d3a71b8c05f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        # No foreign key to anything. A job is deliberately generic: the queue
        # knows nothing about datasets, investigations or plans, and adding a
        # `dataset_version_id` column would mean adding one per job type and a
        # nullable forest of them. The payload carries ids; the handler knows
        # what they mean.
        sa.Column("type", sa.Text(), nullable=False),
        # Ids only, never objects — the same constraint week 7 put on graph
        # state. A job row may be claimed by another process on another
        # machine after a redeploy, so anything that cannot survive a JSON
        # round trip cannot survive the gap between enqueue and claim.
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'QUEUED'")),
        # Lower sorts first. Resume beats a first profile: a human is waiting
        # on the approval they just gave, and nobody is watching an upload.
        sa.Column("priority", sa.SmallInteger(), nullable=False, server_default=sa.text("100")),
        # Incremented **at claim time**, not at failure time. A worker that is
        # OOM-killed never reaches its failure handler, so a counter that
        # moved on failure would never move for exactly the jobs most likely
        # to be poison — and such a job would be reaped, requeued, and kill
        # the next worker, forever. Counting at claim means even a hard kill
        # is counted and the budget really does run out.
        sa.Column("attempts", sa.SmallInteger(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_attempts", sa.SmallInteger(), nullable=False, server_default=sa.text("3")),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        # Backoff is expressed as a *timestamp*, not a sleep. A worker never
        # waits for a retry; it simply does not see the row until the clock
        # passes it. That is what makes a retry survive the worker's death.
        sa.Column(
            "run_after", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        # The lease. Deliberately a column rather than a held row lock: a lock
        # dies with its connection and is invisible from outside, so no reaper
        # could tell a busy worker from a dead one. A timestamp anyone can
        # read is what makes crash recovery a plain UPDATE.
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("locked_by", sa.Text()),
        sa.Column("last_error", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "status IN ('QUEUED','RUNNING','COMPLETED','FAILED','DEAD',"
            "'CANCEL_REQUESTED','CANCELLED')",
            name="jobs_status_check",
        ),
        # The type allow-list, enforced by the database as well as by the
        # registry in Python. A row whose type nothing can handle is a job
        # that will be claimed, refused and retried until it dies — cheaper to
        # make unrepresentable, per CLAUDE.md §6.
        sa.CheckConstraint(
            "type IN ('profile_dataset','run_investigation','resume_investigation')",
            name="jobs_type_check",
        ),
        sa.CheckConstraint("attempts >= 0 AND max_attempts > 0", name="jobs_attempts_check"),
        # A job holds a lease exactly when it is being worked on. Stated as an
        # equivalence, not an implication, because both directions are real
        # bugs: a RUNNING row with no expiry is a job no reaper can ever
        # recover — invisible, permanent, discoverable only by someone
        # noticing the work never happened — and a QUEUED row with an expiry
        # left behind is a row the reaper will keep "recovering" forever.
        sa.CheckConstraint(
            "(status IN ('RUNNING','CANCEL_REQUESTED')) = (lease_expires_at IS NOT NULL)",
            name="jobs_lease_consistency_check",
        ),
        # A leased job must name its holder. `locked_by` is deliberately *not*
        # cleared when the job finishes: "which worker ran this, and when did
        # it stop heartbeating" is the first question asked of a queue that
        # misbehaved, and a column blanked on completion cannot answer it.
        sa.CheckConstraint(
            "status NOT IN ('RUNNING','CANCEL_REQUESTED') OR locked_by IS NOT NULL",
            name="jobs_locked_by_check",
        ),
    )

    # The claim query's index. `WHERE status = 'QUEUED'` is what makes it
    # **partial**, and that is the point: after a month of running, this table
    # is millions of COMPLETED rows and a handful of pending ones. A full
    # index would grow with the history and make every claim slower over time,
    # while a partial index stays proportional to the *backlog* — which is
    # roughly constant. Column order matches the query's ORDER BY so the sort
    # is read off the index instead of performed.
    op.execute(
        """
        CREATE INDEX jobs_claim_idx ON jobs (priority, run_after)
        WHERE status = 'QUEUED'
        """
    )

    # The reaper's index, partial for the same reason: it only ever asks about
    # jobs currently leased, which is at most a few per worker.
    op.execute(
        """
        CREATE INDEX jobs_lease_idx ON jobs (lease_expires_at)
        WHERE status IN ('RUNNING', 'CANCEL_REQUESTED')
        """
    )

    # "One *outstanding* job per key", not "one ever" — see the module
    # docstring. This is the constraint that makes `ON CONFLICT DO NOTHING`
    # meaningful, and therefore the thing that lets a duplicate enqueue happen
    # inside someone else's transaction without aborting it.
    op.execute(
        """
        CREATE UNIQUE INDEX jobs_idempotency_uq ON jobs (idempotency_key)
        WHERE status IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED')
        """
    )

    op.execute(
        "CREATE TRIGGER jobs_set_updated_at BEFORE UPDATE ON jobs "
        "FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS jobs_set_updated_at ON jobs")
    op.drop_table("jobs")
