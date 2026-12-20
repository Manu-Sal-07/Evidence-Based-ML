"""Migrations are verified by running them, both directions.

A migration that has only ever been run forward, once, on one machine is an
untested migration — and the first time you need `downgrade` it is usually
during an incident.

These tests own a **separate Postgres container** rather than sharing the
session-scoped one. They are deliberately destructive: `downgrade base` drops
every table, which silently pulled the schema out from under every other test
that happened to run afterwards. A test that destroys shared state has to own
that state.
"""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, text
from testcontainers.postgres import PostgresContainer

from app.config import get_settings

pytestmark = pytest.mark.integration

ALEMBIC_INI = Path(__file__).parents[2] / "alembic.ini"


@pytest.fixture(scope="module")
def migration_postgres_url():
    """A throwaway database these tests are free to tear down entirely."""
    with PostgresContainer("postgres:16", driver="psycopg") as container:
        yield container.get_connection_url()


@pytest.fixture
def postgres_url(migration_postgres_url):
    # Shadows the session-scoped fixture of the same name, so nothing in this
    # module can reach the database the rest of the suite depends on.
    return migration_postgres_url


@pytest.fixture
def alembic_config(postgres_url, monkeypatch):
    # alembic's env.py builds its engine from app settings, so pointing the
    # settings at the container is all that's needed. Env vars outrank the
    # developer's .env in pydantic-settings, so this is deterministic.
    monkeypatch.setenv("DATABASE_URL", postgres_url)
    # The rest of Settings' required fields: a developer's .env supplies them locally, CI has none.
    monkeypatch.setenv("JWT_SECRET", "integration-test-signing-key-at-least-32-chars")
    monkeypatch.setenv("S3_ACCESS_KEY", "minioadmin")
    monkeypatch.setenv("S3_SECRET_KEY", "minioadmin")
    get_settings.cache_clear()
    try:
        yield Config(str(ALEMBIC_INI))
    finally:
        get_settings.cache_clear()


def _function_exists(engine, name: str) -> bool:
    with engine.connect() as connection:
        return bool(
            connection.execute(
                text("SELECT 1 FROM pg_proc WHERE proname = :name"), {"name": name}
            ).first()
        )


def test_upgrade_then_downgrade_round_trips(alembic_config, postgres_url):
    engine = create_engine(postgres_url)

    command.upgrade(alembic_config, "head")
    assert _function_exists(engine, "set_updated_at")

    command.downgrade(alembic_config, "base")
    assert not _function_exists(engine, "set_updated_at")


def test_set_updated_at_actually_maintains_the_column(alembic_config, postgres_url):
    # Asserting the function exists proves the migration ran; asserting it
    # changes a row proves the migration is correct.
    engine = create_engine(postgres_url)
    command.upgrade(alembic_config, "head")

    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    CREATE TABLE trigger_probe (
                        id INTEGER PRIMARY KEY,
                        note TEXT,
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
            )
            connection.execute(
                text(
                    """
                    CREATE TRIGGER trigger_probe_set_updated_at
                    BEFORE UPDATE ON trigger_probe
                    FOR EACH ROW EXECUTE FUNCTION set_updated_at()
                    """
                )
            )
            connection.execute(
                text(
                    "INSERT INTO trigger_probe (id, note, updated_at) "
                    "VALUES (1, 'before', TIMESTAMPTZ '2000-01-01 00:00:00Z')"
                )
            )

        with engine.begin() as connection:
            # The UPDATE deliberately does not touch updated_at — the point
            # is that the database maintains it regardless of what the
            # writer remembered to set.
            connection.execute(text("UPDATE trigger_probe SET note = 'after' WHERE id = 1"))
            updated_at = connection.execute(
                text("SELECT updated_at FROM trigger_probe WHERE id = 1")
            ).scalar_one()

        assert updated_at.year > 2000
    finally:
        with engine.begin() as connection:
            connection.execute(text("DROP TABLE IF EXISTS trigger_probe"))
        command.downgrade(alembic_config, "base")
