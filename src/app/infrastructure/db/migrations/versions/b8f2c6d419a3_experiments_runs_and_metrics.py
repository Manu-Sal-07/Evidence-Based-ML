"""Experiments, experiment runs and metrics

Revision ID: b8f2c6d419a3
Revises: a4e93c17b508
Create Date: 2026-09-15

`data-model.md` §3.4. Three tables for what could naively be one, and the
shape is the point.

**Why `experiment_runs` is a table rather than a column.** The obvious design
stores one averaged metric per experiment. It is also the design that makes
the product impossible: week 11's Skeptic exists to answer "is this 1.5%
improvement real?", and the only thing that can answer it is the spread across
folds. A mean computed at write time has already destroyed the evidence. So
each fold gets a row, each row gets its metrics, and the aggregate is computed
at read time where it can still be interrogated.

**Why `metrics` is a table rather than JSONB.** `metrics (name, value)` with a
unique constraint per run means "compare pr_auc across every candidate in this
execution" is an indexed join rather than a JSONB scan, and a typo'd metric
name is a constraint violation rather than a key nobody notices is missing.
`resource_usage` stays JSONB because it is diagnostic, never queried by key,
and its shape varies by exit reason.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b8f2c6d419a3"
down_revision: str | Sequence[str] | None = "a4e93c17b508"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "experiments",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "execution_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("executions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        # BASELINE or CANDIDATE, and the distinction is load-bearing rather
        # than descriptive. CONTEXT.md §28: every serious experiment needs a
        # baseline, and week 11 compares candidates *against* it. Without a
        # column saying which is which, "did this model beat the honest floor"
        # would be answered by string-matching a model key.
        sa.Column("kind", sa.Text(), nullable=False),
        # The allow-listed key, never an importable path (ADR-003). Stored
        # rather than derived from the plan document so a query can group by
        # model without parsing JSONB.
        sa.Column("model_key", sa.Text(), nullable=False),
        sa.Column(
            "hyperparams", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        sa.Column("validation_spec", postgresql.JSONB(), nullable=False),
        # Which executor produced these numbers. Without it, a rerun that
        # disagrees with a stored result is unexplainable: "the metric moved"
        # and "the code that computes the metric changed" are different
        # events, and only one of them is about the data.
        sa.Column("executor_version", sa.Text(), nullable=False),
        # The pinned sandbox image. The other half of the reproducibility
        # claim — same spec, same dataset bytes, same image, same numbers —
        # and the only one that records the versions of pandas and
        # scikit-learn that were actually in force.
        sa.Column("sandbox_image", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        # No cascade: an experiment points at the exact plan version that
        # produced it, and that pointer is evidence. Deleting the plan is
        # refused rather than quietly orphaning the record — the same rule
        # `executions.plan_version_id` follows.
        sa.Column(
            "plan_version_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("plan_versions.id"),
            nullable=False,
        ),
        sa.CheckConstraint("kind IN ('BASELINE','CANDIDATE')", name="experiments_kind_check"),
        # One experiment per plan version per execution. Approving a plan
        # creates one execution, and the resume job may be redelivered at
        # least once (ADR-004) — so this is what stops a redelivery from
        # training the same model twice and storing two sets of metrics that
        # differ only by random noise. The idempotency of the whole execution
        # path rests on this constraint.
        sa.UniqueConstraint(
            "execution_id", "plan_version_id", name="experiments_execution_plan_uq"
        ),
    )
    op.create_index("experiments_execution_idx", "experiments", ["execution_id"])

    op.create_table(
        "experiment_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "experiment_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("experiments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        # NULL means a holdout or aggregate run rather than a numbered fold.
        # Nothing produces one yet; the column exists because `data-model.md`
        # specifies it and because a holdout strategy is the obvious next
        # validation kind.
        sa.Column("fold_index", sa.Integer()),
        sa.Column("status", sa.Text(), nullable=False),
        # peak memory, cpu seconds, and above all `exit_reason`. ADR-005:
        # "Kills must be attributable... 'Failed' with no reason is useless to
        # a user." A user told `oom_killed` knows to shrink the model; one
        # told `timeout` knows to cut the folds; one told only "failed" knows
        # nothing and will ask us.
        sa.Column("resource_usage", postgresql.JSONB()),
        # Stays NULL in V1. Week 9 deliberately does not persist fitted
        # models: nothing reads one back, and a stored model is a pickle —
        # the deserialisation vector ADR-005 names. The column is kept so the
        # schema is ready when a download feature has a consumer.
        sa.Column("artifact_uri", sa.Text()),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('RUNNING','COMPLETED','FAILED')", name="experiment_runs_status_check"
        ),
        # One row per fold per experiment. A redelivered job that got as far
        # as writing fold 3 cannot write it twice.
        sa.UniqueConstraint("experiment_id", "fold_index", name="experiment_runs_fold_uq"),
    )
    op.create_index("experiment_runs_experiment_idx", "experiment_runs", ["experiment_id"])

    op.create_table(
        "metrics",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "experiment_run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("experiment_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.Text(), nullable=False),
        # DOUBLE PRECISION, not NUMERIC. These are measurements, not money:
        # they are produced by floating-point arithmetic in scikit-learn, and
        # storing them as exact decimals would imply a precision the
        # computation never had.
        sa.Column("value", sa.Float(precision=53), nullable=False),
        # NaN and infinity are representable in a DOUBLE PRECISION column and
        # would survive all the way into an evidence row and a Skeptic
        # comparison, where `nan > threshold` is silently False in Python and a
        # model that produced garbage reads as one that merely underperformed.
        # `compute_metrics` already omits metrics it cannot compute; this is
        # the database refusing to store one if that ever regresses, because
        # the application is not the only thing that writes to this table.
        #
        # **Written as `value <> 'NaN'` and not as the usual `value = value`
        # trick, because that trick does not work in Postgres.** IEEE 754 says
        # NaN is equal to nothing including itself, so `v = v` is the standard
        # portable finiteness test — but Postgres deliberately departs from the
        # standard and defines NaN as *equal to itself* and greater than every
        # other value, so that float columns have a total order for B-tree
        # indexes and sorting. Measured before fixing it:
        #
        #     SELECT 'NaN'::float8 = 'NaN'::float8;   -- t, in Postgres
        #
        # The first version of this constraint used `value = value` and
        # accepted NaN silently. It is the worst class of constraint bug: one
        # that looks like a control, passes review, and enforces nothing.
        sa.CheckConstraint(
            "value <> 'NaN'::float8 "
            "AND value <> 'Infinity'::float8 "
            "AND value <> '-Infinity'::float8",
            name="metrics_value_is_finite_check",
        ),
        sa.UniqueConstraint("experiment_run_id", "name", name="metrics_run_name_uq"),
    )
    # Serves week 11's cross-experiment comparison: "every pr_auc in this
    # investigation", which is a name-first lookup.
    op.create_index("metrics_name_idx", "metrics", ["name"])


def downgrade() -> None:
    op.drop_index("metrics_name_idx", table_name="metrics")
    op.drop_table("metrics")
    op.drop_index("experiment_runs_experiment_idx", table_name="experiment_runs")
    op.drop_table("experiment_runs")
    op.drop_index("experiments_execution_idx", table_name="experiments")
    op.drop_table("experiments")
