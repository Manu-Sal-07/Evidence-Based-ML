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
