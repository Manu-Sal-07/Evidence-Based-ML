"""Shared fixtures for tests that need a real database.

Lives at the tests/ root rather than under tests/integration/ so that
tests/security/ — a first-class package per the threat model — can use the
same real Postgres and the same app instance. Fixtures are lazy, so unit
tests that never request them never start a container.

Not SQLite, and not a shared dev database. SQLite would silently accept
things Postgres rejects (and lacks the triggers, JSONB and constraints this
schema is built on), so a green SQLite suite would prove nothing about
production. A shared dev database makes tests order-dependent and lets one
failing run poison the next.
"""

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from testcontainers.postgres import PostgresContainer

from app.api.main import create_app
from app.config import Settings, get_settings

ALEMBIC_INI = Path(__file__).parents[1] / "alembic.ini"

JWT_SECRET = "integration-test-signing-key-at-least-32-chars"
PASSWORD = "correct-horse-battery-staple"


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    # Session-scoped: starting a container costs seconds, and every test
    # here is happy to share one as long as it cleans up after itself.
    with PostgresContainer("postgres:16", driver="psycopg") as container:
        yield container.get_connection_url()


@pytest.fixture(scope="session")
def migrated_postgres_url(postgres_url: str) -> str:
    """Apply the real migrations once, then hand out the URL.

    Deliberately not `Base.metadata.create_all`: that would test a schema
    the migrations never produced, and the migrations are what actually runs
    in production.
    """
    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = postgres_url
    get_settings.cache_clear()
    command.upgrade(Config(str(ALEMBIC_INI)), "head")
    if previous is None:
        del os.environ["DATABASE_URL"]
    else:
        os.environ["DATABASE_URL"] = previous
    get_settings.cache_clear()
    return postgres_url


@pytest.fixture
def clean_tables(migrated_postgres_url: str) -> Iterator[None]:
    """Truncate between tests so ordering can never matter."""
    yield
    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        connection.execute(
            text("TRUNCATE projects, refresh_tokens, users RESTART IDENTITY CASCADE")
        )
    engine.dispose()


@pytest.fixture
def app_settings(migrated_postgres_url: str) -> Settings:
    return Settings(
        _env_file=None,
        database_url=migrated_postgres_url,
        environment="ci",
        jwt_secret=JWT_SECRET,
    )


@pytest.fixture
def api(app_settings: Settings, clean_tables: None) -> Iterator[TestClient]:
    # https, not http: environment="ci" sets the refresh cookie Secure, and a
    # Secure cookie is not sent back over plain http — exactly as a browser
    # would behave. Testing over http would have silently exercised a
    # different cookie policy than the one that ships.
    with TestClient(create_app(app_settings), base_url="https://testserver") as client:
        yield client


@pytest.fixture
def password() -> str:
    return PASSWORD


@pytest.fixture
def login(api: TestClient):
    """Register a user, log in, and return ready-to-use auth headers.

    A fixture rather than an importable helper because `tests/` is
    deliberately not a package — see the pytest note in pyproject.toml.
    """

    def _login(email: str = "sri@example.com") -> dict[str, str]:
        registered = api.post("/api/v1/auth/register", json={"email": email, "password": PASSWORD})
        assert registered.status_code == 201, registered.text

        logged_in = api.post("/api/v1/auth/login", json={"email": email, "password": PASSWORD})
        assert logged_in.status_code == 200, logged_in.text
        return {"Authorization": f"Bearer {logged_in.json()['access_token']}"}

    return _login
