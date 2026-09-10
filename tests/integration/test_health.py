"""Readiness against a database that is actually there.

The unit tests cover the 503 path; this covers the one thing they cannot —
that the engine, the pool settings and the driver URL all actually work
against a real Postgres.
"""

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings

pytestmark = pytest.mark.integration


@pytest.fixture
def client(postgres_url):
    settings = Settings(_env_file=None, database_url=postgres_url, environment="ci")
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_readiness_is_200_when_postgres_is_reachable(client):
    response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"postgres": "ok"}}
    assert "retry-after" not in response.headers


def test_liveness_is_200(client):
    assert client.get("/healthz").status_code == 200
