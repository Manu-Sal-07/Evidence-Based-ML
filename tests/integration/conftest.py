"""Integration tests run against a real, throwaway Postgres.

Not SQLite, and not a shared dev database. SQLite would silently accept
things Postgres rejects (and lacks the triggers, JSONB and constraints this
schema is built on), so a green SQLite suite would prove nothing about
production. A shared dev database makes tests order-dependent and lets one
failing run poison the next.
"""

from collections.abc import Iterator

import pytest
from testcontainers.postgres import PostgresContainer


@pytest.fixture(scope="session")
def postgres_url() -> Iterator[str]:
    # Session-scoped: starting a container costs seconds, and every test
    # here is happy to share one as long as it cleans up after itself.
    with PostgresContainer("postgres:16", driver="psycopg") as container:
        yield container.get_connection_url()
