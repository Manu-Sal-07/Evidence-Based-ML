"""API-edge behaviour with no database available.

Deliberately unit-level: the app points at a port nothing is listening on,
which is exactly the "Postgres is down" case hld.md §6 specifies behaviour
for. A real database appears in the integration tests.
"""

import time

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.config import Settings

UNREACHABLE_DB = "postgresql+psycopg://user:pw@127.0.0.1:1/db"
JWT_SECRET = "unit-test-signing-key-that-is-at-least-32-chars"
# Required settings with no defaults, so every constructed Settings needs them.
S3_CREDS = {"s3_access_key": "unit-test-key", "s3_secret_key": "unit-test-secret"}


@pytest.fixture
def client():
    settings = Settings(
        _env_file=None,
        database_url=UNREACHABLE_DB,
        environment="ci",
        log_format="json",
        jwt_secret=JWT_SECRET,
        **S3_CREDS,
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_liveness_is_ok_even_though_the_database_is_down(client):
    # Liveness must not depend on Postgres — otherwise a database blip
    # restarts every API process.
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_reports_503_with_retry_after_when_postgres_is_unreachable(client):
    started = time.perf_counter()
    response = client.get("/readyz")
    elapsed = time.perf_counter() - started

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"

    error = response.json()["error"]
    assert error["code"] == "service_unavailable"
    assert error["correlation_id"]

    # Regression guard: without connect_args["connect_timeout"] this took
    # ~130s (measured), by which point any real probe has given up while the
    # request still holds a threadpool thread. Margin is deliberately wide
    # so this fails on the bug, not on a slow machine.
    assert elapsed < 20


def test_every_response_carries_a_correlation_id_header(client):
    response = client.get("/healthz")
    assert len(response.headers["x-request-id"]) == 32


def test_safe_inbound_request_id_is_reused(client):
    response = client.get("/healthz", headers={"X-Request-ID": "trace-abc_123"})
    assert response.headers["x-request-id"] == "trace-abc_123"


def test_hostile_inbound_request_id_is_discarded(client):
    forged = "abc\nlevel=error event=forged"
    response = client.get("/healthz", headers={"X-Request-ID": forged})
    assert response.headers["x-request-id"] != forged


def test_unknown_route_uses_the_error_envelope(client):
    response = client.get("/does-not-exist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "http_error"


def test_unhandled_exception_returns_a_generic_500_without_leaking_details():
    settings = Settings(
        _env_file=None,
        database_url=UNREACHABLE_DB,
        environment="ci",
        jwt_secret=JWT_SECRET,
        **S3_CREDS,
    )
    app = create_app(settings)

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("SELECT secret FROM users -- must never reach the client")

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/boom")

    assert response.status_code == 500
    body = response.text
    assert "SELECT secret" not in body
    assert "Traceback" not in body
    error = response.json()["error"]
    assert error["code"] == "internal_error"
    assert error["message"] == "An internal error occurred."
    # Still correlatable: the real cause is in the log under this ID.
    assert error["correlation_id"]
