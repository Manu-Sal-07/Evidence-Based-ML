"""Evidence, claims and the claim-evidence graph

Revision ID: c1e7a90b3d64
Revises: b8f2c6d419a3
Create Date: 2026-09-16

`data-model.md` §3.5. Three tables, and the shape of the third is the week's
database lesson: **a many-to-many relationship that carries its own attribute
is a table, not an array column.**

The tempting design is `claims.supporting_evidence UUID[]`. Postgres supports
it, it reads nicely, and it is wrong here for four separate reasons:

1. The relation — SUPPORTS or CONTRADICTS — is a property of the *edge*, not
   of either endpoint. An array would need two arrays today and a third the
   moment a REFUTES-IN-PART arrives.
2. An array element cannot be foreign-keyed. `claims.evidence_ids` could name
   an evidence row that was never written, which is exactly the failure
   CONTEXT.md §16 wants impossible.
3. "What else does this evidence bear on?" — the question the Skeptic asks —
   becomes a sequential scan over every claim with an array containment
   operator, rather than an index lookup on `claim_evidence (evidence_id)`.
4. Adding one edge rewrites the whole claim row, so two agents linking
   different evidence to the same claim concurrently lose one of the two
   writes.

The join table costs one extra JOIN and buys all four back.

**Two columns extend §3.5 as written**, both for idempotency, and both
following the precedent week 9 set when it added `executor_version` and
`sandbox_image` to §3.4. `evidence.derivation_key` is NOT NULL and unique per
investigation; `claims.derivation_key` is nullable and unique per
investigation where present. Without them, a redelivered `resume_investigation`
job — ADR-004 delivers at least once, and the collection happens in the same
graph run as the training — writes a second identical evidence row, and the
Skeptic counts one fact twice. That is the worst kind of duplicate: not an
error, just a quietly doubled weight of evidence.

The asymmetry between the two is deliberate and rests on a Postgres detail
worth knowing: **NULLs are distinct in a unique index.** Every evidence row is
derived from something, so its key is NOT NULL. A claim may be typed by a
human and have no derivation at all, so its key is nullable — and because
Postgres treats each NULL as distinct, the same unique constraint permits any
number of hand-written claims while still binding every derived one. No
partial index is needed to get that behaviour; it is the default.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "c1e7a90b3d64"
down_revision: str | Sequence[str] | None = "b8f2c6d419a3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "evidence",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("investigation_id", postgresql.UUID(as_uuid=True), nullable=False),
        # Denormalised from the investigation, as `executions.project_id` is,
        # and constrained the same way — see the composite FK below. It exists
        # so authorizing a read of an investigation's evidence is one indexed
        # lookup rather than a walk up to `projects`.
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        # Deliberately *not* a CHECK-constrained closed set, unlike almost
        # every other status column in this schema. Week 10 writes four kinds
        # and week 11 adds more from the Skeptic and the Decision agent; a
        # closed set here would mean a migration every time a new kind of fact
        # becomes citable, which would make this table the thing every
        # feature has to ask permission from. The closed set lives in
        # `domain/evidence.py` where it is cheap to extend, and nothing
        # user-supplied ever reaches this column.
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        # --- provenance (CONTEXT.md §32) --------------------------------------
        # All three nullable, because they are genuinely not all applicable:
        # a LEAKAGE_SIGNAL has a dataset version and no experiment, and a
        # DATASET_PROFILE has neither an execution nor an experiment. Making
        # them NOT NULL would force a sentinel, and a sentinel in a provenance
        # column is a lie with a UUID in it.
        #
        # No ON DELETE CASCADE on the dataset version: an evidence row is the
        # record that a claim was once supported, and deleting the data must
        # be refused rather than allowed to quietly erase the citation.
        sa.Column(
            "dataset_version_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("dataset_versions.id"),
        ),
        sa.Column(
            "execution_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("executions.id", ondelete="CASCADE"),
        ),
        sa.Column(
            "experiment_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("experiments.id", ondelete="CASCADE"),
        ),
        # Which code produced this row, and at what version. For a derived
        # comparison that is `evidence_deriver`; for a leakage signal it is
        # the *detector's* name and version, not the deriver's — the deriver
        # reshaped the row, it did not discover the leak, and recording
        # otherwise would make the one field that exists for provenance lie.
        sa.Column("tool", sa.Text(), nullable=False),
        sa.Column("tool_version", sa.Text(), nullable=False),
        sa.Column(
            "parameters", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        # The idempotency key. See the module docstring.
        sa.Column("derivation_key", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        # The composite FK week 7 introduced for `executions`, for the same
        # reason: a denormalised `project_id` is a second source of truth, and
        # a second source of truth that can disagree with the first turns an
        # authz shortcut into a cross-project IDOR. This makes the disagreement
        # unrepresentable rather than merely untested.
        sa.ForeignKeyConstraint(
            ["investigation_id", "project_id"],
            ["investigations.id", "investigations.project_id"],
            name="evidence_investigation_project_fk",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "investigation_id", "derivation_key", name="evidence_derivation_key_uq"
        ),
    )
    # §3.5's index, and the shape matters: `(investigation_id, kind)` serves
    # both "all evidence for this investigation" (leftmost prefix) and "the
    # comparisons for this investigation", which is the Skeptic's actual
    # query. A single-column index on `kind` would serve neither well.
    op.create_index("evidence_investigation_idx", "evidence", ["investigation_id", "kind"])
    # Added beyond §3.5, and not for a query we write: `execution_id` is an
    # ON DELETE CASCADE foreign key, and **Postgres does not index the
    # referencing side of a foreign key automatically.** Without this index,
    # deleting one execution has to sequentially scan `evidence` to find the
    # children to cascade to — and it takes a lock while it does. The index on
    # the *referenced* side (the primary key) does nothing for that direction.
    op.create_index("evidence_execution_idx", "evidence", ["execution_id"])

    op.create_table(
        "claims",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("investigation_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'PROPOSED'")),
        # NUMERIC(3,2) and not DOUBLE PRECISION, unlike `metrics.value`, and
        # the difference is the point: a metric is a measurement, while a
        # confidence is a *graded judgement* on a 0.00-1.00 scale. Two
        # decimal places is all the resolution the concept has, and NUMERIC
        # says so in the schema instead of implying a precision nobody meant.
        sa.Column("confidence", sa.Numeric(3, 2)),
        sa.Column("created_by", sa.Text(), nullable=False),
        sa.Column("derivation_key", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        # Closed sets here, unlike `evidence.kind` — and the distinction is
        # not arbitrary. A status is a state machine the verdict policy
        # switches on, and an unexpected value would silently fall through
        # every branch; an author is an accountability record, and "some
        # component we did not enumerate wrote this claim" is exactly what
        # must not be possible. Both are sets that change by decision, not by
        # feature work.
        sa.CheckConstraint(
            "status IN ('PROPOSED','SUPPORTED','WEAKLY_SUPPORTED','UNSUPPORTED','CONTRADICTED')",
            name="claims_status_check",
        ),
        sa.CheckConstraint(
            "created_by IN ('planner_agent','skeptic_agent','decision_agent','user')",
            name="claims_created_by_check",
        ),
        sa.CheckConstraint("confidence BETWEEN 0 AND 1", name="claims_confidence_range_check"),
        sa.ForeignKeyConstraint(
            ["investigation_id", "project_id"],
            ["investigations.id", "investigations.project_id"],
            name="claims_investigation_project_fk",
            ondelete="CASCADE",
        ),
        # Binds derived claims, permits any number of hand-written ones,
        # because NULLs are distinct in a unique index. See the module
        # docstring.
        sa.UniqueConstraint("investigation_id", "derivation_key", name="claims_derivation_key_uq"),
    )
    op.create_index("claims_investigation_idx", "claims", ["investigation_id", "status"])

    op.create_table(
        "claim_evidence",
        sa.Column(
            "claim_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("claims.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "evidence_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("evidence.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("relation", sa.Text(), nullable=False),
        sa.Column("weight", sa.Numeric(3, 2)),
        # The relation is *part of the key*, not an attribute hanging off a
        # (claim, evidence) pair. That is §3.5's choice and it is the right
        # one: the same measurement can legitimately support one reading of a
        # claim and contradict another, and a two-column PK would force an
        # UPDATE that silently destroys the first relation when the second is
        # recorded.
        sa.PrimaryKeyConstraint("claim_id", "evidence_id", "relation", name="claim_evidence_pk"),
        sa.CheckConstraint(
            "relation IN ('SUPPORTS','CONTRADICTS')", name="claim_evidence_relation_check"
        ),
        sa.CheckConstraint("weight BETWEEN 0 AND 1", name="claim_evidence_weight_range_check"),
    )
    # The reverse direction. The PK already indexes `(claim_id, ...)`, so
    # "what supports this claim?" is covered; this is what makes "what does
    # this evidence bear on?" an index lookup rather than a full scan, and
    # that is the Skeptic's question, not the UI's.
    op.create_index("claim_evidence_evidence_idx", "claim_evidence", ["evidence_id"])


def downgrade() -> None:
    op.drop_index("claim_evidence_evidence_idx", table_name="claim_evidence")
    op.drop_table("claim_evidence")
    op.drop_index("claims_investigation_idx", table_name="claims")
    op.drop_table("claims")
    op.drop_index("evidence_execution_idx", table_name="evidence")
    op.drop_index("evidence_investigation_idx", table_name="evidence")
    op.drop_table("evidence")
