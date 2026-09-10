"""shared set_updated_at trigger function

Revision ID: 5835606634dd
Revises:
Create Date: 2026-09-09 13:40:39.388386

Every table carrying `updated_at` (users, projects, investigations,
executions, jobs, ...) attaches a trigger to this one shared function, so
the column is maintained by the database rather than by whichever code path
happened to do the UPDATE. Application-level maintenance is silently
bypassed by a migration, an admin console, or a 2am psql session — the same
argument data-model.md §3.3 makes for the approved-plan immutability
trigger.

It lives in the first migration because later migrations depend on it
existing; nothing else in this revision, since no table exists yet.
"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "5835606634dd"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE OR REPLACE FUNCTION set_updated_at() RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = now();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
        """
    )


def downgrade() -> None:
    op.execute("DROP FUNCTION IF EXISTS set_updated_at();")
