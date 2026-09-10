"""Readiness against a database that is actually there.

The unit tests cover the 503 path; this covers the one thing they cannot —
that the engine, the pool settings and the driver URL all actually work
against a real Postgres.
"""

import pytest

pytestmark = pytest.mark.integration


def test_readiness_is_200_when_postgres_is_reachable(api):
    response = api.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"postgres": "ok"}}
    assert "retry-after" not in response.headers


def test_liveness_is_200(api):
    assert api.get("/healthz").status_code == 200
