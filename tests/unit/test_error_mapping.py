"""`api/errors.py`: every error response is JSON-safe, including the one
kind of validation failure this codebase had never produced before.

A minimal FastAPI app, not the real one — this is about the exception
handler's own contract with `json.dumps`, which does not need Postgres,
Redis or a real route to be wrong or right.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, model_validator

from app.api.errors import register_exception_handlers


class _Body(BaseModel):
    name: str | None = None
    description: str | None = None

    @model_validator(mode="after")
    def _at_least_one(self) -> _Body:
        if self.name is None and self.description is None:
            raise ValueError("at least one of name or description must be provided")
        return self


def _app() -> FastAPI:
    app = FastAPI()
    register_exception_handlers(app)

    @app.post("/probe")
    def probe(body: _Body) -> dict[str, str]:  # pragma: no cover - never reached on failure
        return {"ok": "true"}

    return app


def test_a_model_validator_raising_valueerror_produces_a_clean_422() -> None:
    """The regression this pins: `UpdateProjectRequest`'s `@model_validator`
    was the first place in this codebase a custom validator raised
    `ValueError`, and it turned every one of its own failures into a 500 —
    `json.dumps` cannot serialize the exception object Pydantic puts in
    `errors()[i]['ctx']['error']`. Found while writing week 15's own tests
    for that endpoint, fixed at the one place every route shares.
    """
    client = TestClient(_app())
    response = client.post("/probe", json={})

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_input"
    # The message the validator wrote, readable in the response, not just
    # buried in a server log.
    assert "at least one of name or description" in str(body["error"]["details"])


def test_an_ordinary_field_constraint_still_reports_which_field() -> None:
    client = TestClient(_app())
    response = client.post("/probe", json={"name": 5})  # wrong type, not missing

    assert response.status_code == 422
    [error] = response.json()["error"]["details"]["errors"]
    assert error["loc"] == ["body", "name"]


def test_pool_exhaustion_is_a_503_with_retry_after_not_a_500() -> None:
    """The week-12 load test's real ceiling: `QueuePool limit ... reached`
    leaked out as a 500 `internal_error`. Overload is retryable, so the client
    must be told to back off (503 + Retry-After), not that the server is broken.

    The exhaustion is real, not a hand-built exception: a one-connection pool
    that is already checked out, so the second checkout times out the same way
    production's does. Only the connection factory is fake (stdlib sqlite).
    """
    import sqlite3

    from sqlalchemy import create_engine
    from sqlalchemy.pool import QueuePool

    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(":memory:", check_same_thread=False),
        poolclass=QueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=0.05,
    )
    app = _app()

    @app.get("/db")
    def db() -> dict[str, str]:
        with engine.connect():  # the second concurrent checkout never gets one
            return {"ok": "true"}

    held = engine.connect()
    try:
        response = TestClient(app, raise_server_exceptions=False).get("/db")
    finally:
        held.close()

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    body = response.json()["error"]
    assert body["code"] == "service_unavailable"
    # Pool sizes are internal detail and must not reach the client.
    assert "QueuePool" not in response.text
    assert "limit of size" not in response.text
