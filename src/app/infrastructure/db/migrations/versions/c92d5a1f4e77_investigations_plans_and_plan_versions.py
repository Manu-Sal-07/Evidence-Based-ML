"""investigations, plans and plan_versions

Revision ID: c92d5a1f4e77
Revises: b71c4e02af35
Create Date: 2026-09-12

`data-model.md` §3.3. Three tables, and two constraints that carry most of the
weight.

**"Approved with no approver" is made unrepresentable.** Not "prevented by the
service layer" — unrepresentable. An audit trail whose integrity depends on
every future code path remembering to set a column is not an audit trail.

The constraint here is *not* written the way §3.3 specifies, and the reason is
recorded at the constraint itself: the document's equivalence form would force
a superseded plan to erase its own approver. Corrected in the doc as well.

**The immutability trigger.** `data-model.md` is explicit about why this is a
trigger and not an application check: "Application-level immutability protects
you from your own code paths. A trigger protects you from your own code paths
*plus* the migration script, the admin console, and the 2 a.m. `psql` session.
Auditability that depends on nobody making a mistake is not auditability."

`investigations` is created here, minimal, because `plans.investigation_id`
has a foreign key to it and plan versioning cannot be tested without one —
the same reasoning that put a minimal `projects` table in week 2 so resource
authorization had something to guard. The LangGraph machinery that drives
`status` and `thread_id` arrives in week 7; the columns are created now so that
week is a state machine rather than a migration plus a state machine.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "c92d5a1f4e77"
down_revision: str | Sequence[str] | None = "b71c4e02af35"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_INVESTIGATION_STATUSES = (
    "CREATED",
    "UNDERSTANDING",
    "INVESTIGATING",
    "PLANNING",
    "AWAITING_APPROVAL",
    "EXECUTING",
    "EVALUATING",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "NEEDS_LLM",
)


def upgrade() -> None:
    op.create_table(
        "investigations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "project_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            nullable=False,
        ),
        # No ON DELETE CASCADE, deliberately: an investigation must not be
        # silently erased because someone tidied up a dataset version. The
        # delete is refused instead, which is the correct outcome for a record
        # that exists to be auditable.
        sa.Column(
            "dataset_version_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("dataset_versions.id"),
            nullable=False,
        ),
        sa.Column("user_request", sa.Text(), nullable=False),
        # Filled by week 6's ProblemSpec validation, or by week 7's LLM node.
        sa.Column("problem_spec", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'CREATED'")),
        sa.Column("thread_id", sa.Text(), nullable=True),
        sa.Column("revision_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "created_by",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id"),
            nullable=False,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in _INVESTIGATION_STATUSES) + ")",
            name="investigations_status_check",
        ),
        # The Skeptic's revision loop bound, expressed as a database
        # constraint. `data-model.md`: "An agent loop bounded only in Python is
        # bounded only until a bug removes the bound; a CHECK cannot be argued
        # with." This is the difference between an agent that cannot loop
        # forever and one that has not looped forever yet.
        sa.CheckConstraint(
            "revision_count >= 0 AND revision_count <= 2",
            name="investigations_revision_count_check",
        ),
    )
    op.create_index(
        "investigations_project_idx",
        "investigations",
        ["project_id", sa.text("created_at DESC")],
    )
    # Redundant on its own — `id` is already the primary key — and that is the
    # point: it exists so a *child* table carrying a denormalised `project_id`
    # can declare a composite foreign key to `(id, project_id)` and have the
    # database enforce that the two agree. Week 2 added the same shape to
    # `projects (id, owner_id)` for exactly this reason.
    #
    # `executions` is the first table to use it. Without it, a denormalised
    # owner is a second source of truth that can silently disagree with the
    # first, which turns an authz shortcut into a cross-project IDOR.
    op.create_unique_constraint(
        "investigations_id_project_uniq", "investigations", ["id", "project_id"]
    )
    op.execute(
        "CREATE TRIGGER investigations_set_updated_at BEFORE UPDATE ON investigations "
        "FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
    )

    op.create_table(
        "plans",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "investigation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("investigations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_index("plans_investigation_idx", "plans", ["investigation_id"])

    op.create_table(
        "plan_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "plan_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("plans.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("version", sa.Integer(), nullable=False),
        # The declarative PlanSpec (ADR-003). JSONB because it is written once
        # and read many times, and because a plan diff between versions is a
        # query rather than an application concern.
        sa.Column("spec", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False, server_default=sa.text("'PROPOSED'")),
        sa.Column("created_by", sa.Text(), nullable=False),
        sa.Column(
            "approved_by", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=True
        ),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("plan_id", "version", name="plan_versions_plan_version_uniq"),
        sa.CheckConstraint(
            "status IN ('PROPOSED','APPROVED','REJECTED','SUPERSEDED')",
            name="plan_versions_status_check",
        ),
        # Who wrote the plan. A closed set because "the agent proposed this"
        # and "a human wrote this" are different provenance claims, and the
        # Skeptic will need to tell them apart.
        sa.CheckConstraint(
            "created_by IN ('planner_agent','user')", name="plan_versions_created_by_check"
        ),
        # Approved without an approver: unrepresentable.
        #
        # **Deliberately weaker than `data-model.md` §3.3 specifies.** That
        # document writes this as an equivalence —
        # `(status = 'APPROVED') = (approved_by IS NOT NULL)` — which also
        # forces every *non*-APPROVED row to have a NULL approver. The flow
        # breaks on it immediately: APPROVED -> SUPERSEDED is the transition a
        # revision uses to retire a plan, and under the equivalence that
        # transition must null out `approved_by`, **erasing the record of who
        # approved it**. A constraint written to protect the audit trail would
        # have been the thing destroying it.
        #
        # Split into two implications instead. "Approved implies an approver"
        # keeps the property that matters; "proposed or rejected implies no
        # approver" stops an approval being fabricated on a row that was never
        # approved. SUPERSEDED is deliberately unconstrained, because it is the
        # one status that can be reached from either side.
        sa.CheckConstraint(
            "(status <> 'APPROVED' OR approved_by IS NOT NULL) "
            "AND (status NOT IN ('PROPOSED','REJECTED') OR approved_by IS NULL)",
            name="plan_versions_approval_check",
        ),
        # And the timestamp travels with the approver, so an approval can
        # never be missing its own time.
        sa.CheckConstraint(
            "(approved_by IS NULL) = (approved_at IS NULL)",
            name="plan_versions_approved_at_check",
        ),
    )
    op.create_index("plan_versions_plan_idx", "plan_versions", ["plan_id", "version"])

    # --- immutability after approval -----------------------------------------
    #
    # The transition an approved row is still allowed to make is APPROVED ->
    # SUPERSEDED, because a later revision must be able to retire it. Every
    # other update is refused, and the `spec` column is frozen outright: a plan
    # whose contents can change after approval is a plan nobody approved.
    op.execute(
        """
        CREATE FUNCTION forbid_approved_plan_mutation() RETURNS TRIGGER AS $$
        BEGIN
            IF OLD.status = 'APPROVED' AND NEW.spec IS DISTINCT FROM OLD.spec THEN
                RAISE EXCEPTION
                    'cannot modify spec of approved plan_version %', OLD.id
                    USING ERRCODE = 'check_violation';
            END IF;
            IF OLD.status = 'APPROVED' AND NEW.status <> 'SUPERSEDED' THEN
                RAISE EXCEPTION
                    'plan_version % is approved and immutable', OLD.id
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END $$ LANGUAGE plpgsql;
        """
    )
    op.execute(
        "CREATE TRIGGER plan_versions_immutable BEFORE UPDATE ON plan_versions "
        "FOR EACH ROW EXECUTE FUNCTION forbid_approved_plan_mutation()"
    )


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS plan_versions_immutable ON plan_versions")
    op.execute("DROP FUNCTION IF EXISTS forbid_approved_plan_mutation()")
    op.drop_index("plan_versions_plan_idx", table_name="plan_versions")
    op.drop_table("plan_versions")
    op.drop_index("plans_investigation_idx", table_name="plans")
    op.drop_table("plans")
    op.drop_constraint("investigations_id_project_uniq", "investigations", type_="unique")
    op.execute("DROP TRIGGER IF EXISTS investigations_set_updated_at ON investigations")
    op.drop_index("investigations_project_idx", table_name="investigations")
    op.drop_table("investigations")
