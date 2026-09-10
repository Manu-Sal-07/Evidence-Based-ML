"""datasets and dataset_versions

Revision ID: da9f8b7800d3
Revises: ee444320fbcf
Create Date: 2026-09-11

data-model.md §3.2. The shape that matters: `datasets` is the mutable
handle (it has a name and can be soft-deleted), `dataset_versions` is
immutable and content-addressed. Bytes live in object storage; this table
holds only the pointer and the checksum, which is what makes "which exact
bytes produced this number" answerable later (ADR-007).

`row_count` and `column_count` are nullable on purpose: they are filled by
profiling in week 4, and week 3 deliberately does not parse uploaded CSVs —
structural parsing happens inside the sandbox (threat-model.md §90).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "da9f8b7800d3"
down_revision: str | Sequence[str] | None = "ee444320fbcf"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        # Points at the composite (id, owner_id)-style key on projects rather
        # than the bare primary key, so a dataset can never reference a
        # project that does not exist. Ownership is resolved by joining to
        # projects, which is the single source of truth for who owns what.
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("id", "project_id", name="datasets_id_project_uq"),
    )
    op.execute(
        "CREATE INDEX datasets_project_idx ON datasets (project_id) WHERE deleted_at IS NULL"
    )

    op.create_table(
        "dataset_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "dataset_id",
            sa.Uuid(),
            sa.ForeignKey("datasets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("storage_uri", sa.Text(), nullable=False),
        # BYTEA, not hex text: 32 raw bytes instead of 64 characters, and no
        # chance of two encodings of the same digest comparing unequal.
        sa.Column("checksum_sha256", sa.LargeBinary(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        # Filled by profiling (week 4), unknown at upload time.
        sa.Column("row_count", sa.BigInteger()),
        sa.Column("column_count", sa.Integer()),
        sa.Column("created_by", sa.Uuid(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        # A zero-byte dataset is not a dataset. Expressed as a constraint so
        # the state is unrepresentable rather than merely unlikely.
        sa.CheckConstraint("size_bytes > 0", name="dataset_versions_size_check"),
        # Version numbers are per-dataset and dense. The unique index is what
        # makes two concurrent uploads racing for version N impossible —
        # one of them loses on the constraint instead of both succeeding.
        sa.UniqueConstraint("dataset_id", "version", name="dataset_versions_dataset_version_uq"),
    )

    # No updated_at trigger here, unlike users/projects: data-model.md §3.2
    # gives `datasets` no updated_at column. Attaching the shared function
    # anyway would raise on the first UPDATE, since it assigns NEW.updated_at.


def downgrade() -> None:
    op.drop_table("dataset_versions")
    op.drop_table("datasets")
