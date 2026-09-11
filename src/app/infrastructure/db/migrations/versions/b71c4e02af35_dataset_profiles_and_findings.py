"""dataset_profiles and dataset_findings

Revision ID: b71c4e02af35
Revises: da9f8b7800d3
Create Date: 2026-09-12

`data-model.md` §3.2. Two tables with deliberately different shapes, because
they answer different questions.

`dataset_profiles` is **one row per dataset version** — enforced by a UNIQUE
constraint on `dataset_version_id`, not by an application check. That single
constraint is what makes the week-8 job handler safely retryable: an
at-least-once queue will eventually deliver the same profiling job twice, and
the second delivery must not silently produce a second, possibly-different
profile of the same immutable bytes. The database refuses it; the handler
maps the violation to "already done" and acks.

That uniqueness is also what makes caching free. A dataset version is
immutable and has at most one profile, so a cached profile can never go
stale — there is no invalidation path to get wrong, because there is no
update path at all.

`dataset_findings` is many-per-version and carries `detector` /
`detector_version` on every row. Week 5's evaluation harness compares
precision and recall *across detector versions* on the same labelled suite;
without the version on the finding itself, a re-run overwrites the history
you would need to tell whether a change helped.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "b71c4e02af35"
down_revision: str | Sequence[str] | None = "da9f8b7800d3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "dataset_profiles",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "dataset_version_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("dataset_versions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        # JSONB not JSON: JSON stores the source text verbatim and reparses on
        # every read, while JSONB stores a decomposed binary form that can be
        # indexed and queried. The profile is written once and read many
        # times, which is exactly the case JSONB is for (data-model.md §2).
        sa.Column("profile", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("profiler_version", sa.Text(), nullable=False),
        sa.Column(
            "computed_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    # The idempotency guarantee, spelled as a constraint rather than an
    # `if exists` check in Python — which would be a TOCTOU race the moment
    # two workers pick up a duplicate job at the same time.
    op.create_unique_constraint(
        "dataset_profiles_version_uniq", "dataset_profiles", ["dataset_version_id"]
    )

    op.create_table(
        "dataset_findings",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "dataset_version_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("dataset_versions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("severity", sa.Text(), nullable=False),
        sa.Column("column_name", sa.Text(), nullable=True),
        # NUMERIC(3,2), not a float: a confidence is compared against
        # thresholds and shown to a human, and binary floating point cannot
        # represent 0.9 exactly. NUMERIC can.
        sa.Column("confidence", sa.Numeric(3, 2), nullable=True),
        sa.Column(
            "detail",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("detector", sa.Text(), nullable=False),
        sa.Column("detector_version", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        # Severity is a closed set the verdict policy (week 11) switches on.
        # A CHECK makes an unknown severity unrepresentable rather than
        # something the policy has to defend against at read time.
        sa.CheckConstraint(
            "severity IN ('info','warning','critical')", name="dataset_findings_severity_check"
        ),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0 AND confidence <= 1)",
            name="dataset_findings_confidence_check",
        ),
    )
    # Composite, in this column order, because the findings panel always
    # filters by version first and then orders by severity. A plain index on
    # dataset_version_id would still need a sort; leading with the equality
    # column and following with the ordering column lets Postgres satisfy
    # both from the index (data-model.md §6).
    op.create_index(
        "dataset_findings_version_idx", "dataset_findings", ["dataset_version_id", "severity"]
    )

    # Neither table gets an `updated_at` trigger: both are append-only
    # records of a computation over immutable bytes. A profile that can be
    # updated is a profile that cannot be cited.


def downgrade() -> None:
    op.drop_index("dataset_findings_version_idx", table_name="dataset_findings")
    op.drop_table("dataset_findings")
    op.drop_constraint("dataset_profiles_version_uniq", "dataset_profiles", type_="unique")
    op.drop_table("dataset_profiles")
