"""users, refresh_tokens and projects

Revision ID: ee444320fbcf
Revises: 5835606634dd
Create Date: 2026-09-10

The identity tables from data-model.md §3.1, plus `projects` — the root of
the ownership tree that every later authorization check resolves against
("does this user own the project that owns this row").

Conventions applied here and from now on: UUID primary keys generated
application-side (app.domain.ids, RFC 9562 v7), TEXT + CHECK instead of
native enums so a value can be added or removed in a one-line migration,
and TIMESTAMPTZ everywhere.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import INET

# revision identifiers, used by Alembic.
revision: str = "ee444320fbcf"
down_revision: str | Sequence[str] | None = "5835606634dd"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), nullable=False, server_default="user"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("role IN ('user', 'admin')", name="users_role_check"),
    )
    # Functional unique index: Sri@x.com and sri@x.com are the same account.
    # Enforced by the database rather than by a lower() call the application
    # has to remember on every insert path.
    op.execute("CREATE UNIQUE INDEX users_email_lower_uq ON users (lower(email))")

    op.create_table(
        "refresh_tokens",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        ),
        # One login session = one family. Reuse of any token in a family
        # revokes the whole family, which is what makes rotation more than
        # theatre.
        sa.Column("family_id", sa.Uuid(), nullable=False),
        # SHA-256 of the token, never the token. A database dump must not be
        # a set of working credentials.
        sa.Column("token_hash", sa.LargeBinary(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("replaced_by", sa.Uuid(), sa.ForeignKey("refresh_tokens.id")),
        sa.Column("user_agent", sa.Text()),
        sa.Column("ip", INET(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    # Unique, so a presented token resolves to at most one row — and so the
    # database is the arbiter rather than a SELECT-then-INSERT race.
    op.create_index("refresh_tokens_hash_uq", "refresh_tokens", ["token_hash"], unique=True)
    op.create_index("refresh_tokens_family_idx", "refresh_tokens", ["family_id"])

    op.create_table(
        "projects",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "owner_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        # Composite unique target so child tables can carry a denormalised
        # owner/project pair and have the database enforce that it agrees
        # with the join path (data-model.md §1.5).
        sa.UniqueConstraint("id", "owner_id", name="projects_id_owner_uq"),
    )
    # Partial index: soft-deleted rows are never listed, so they don't belong
    # in the index that serves the listing query.
    op.execute("CREATE INDEX projects_owner_idx ON projects (owner_id) WHERE deleted_at IS NULL")

    for table in ("users", "projects"):
        op.execute(
            f"""
            CREATE TRIGGER {table}_set_updated_at
            BEFORE UPDATE ON {table}
            FOR EACH ROW EXECUTE FUNCTION set_updated_at()
            """
        )


def downgrade() -> None:
    op.drop_table("projects")
    op.drop_table("refresh_tokens")
    op.execute("DROP INDEX IF EXISTS users_email_lower_uq")
    op.drop_table("users")
