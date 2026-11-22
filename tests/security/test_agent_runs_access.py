"""Authorization on `GET /investigations/{id}/runs` — `CLAUDE.md` §8: an
endpoint without an authorization test does not merge.

Cost is not less sensitive than a verdict. Which models a team runs, how
often, and what it spends is somebody's business and not everybody's, so the
endpoint gets the same ownership walk and the same indistinguishable 404 as
every other investigation-scoped read.
"""

from __future__ import annotations

import io
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = pytest.mark.integration

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)


@pytest.fixture
def owned_investigation(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    from sqlalchemy import create_engine

    headers = login("owner@example.com")
    engine = create_engine(migrated_postgres_url)
    worker = Worker(
        engine=engine,
        registry=build_registry(settings=app_settings, engine=engine, sandbox=InProcessSandbox()),
        worker_id="access-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=30,
    )
    try:
        project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers).json()
        upload = api.post(
            f"/api/v1/projects/{project['id']}/datasets",
            files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
            headers=headers,
        ).json()
        worker.run_once()  # profile_dataset — no model needed
        created = api.post(
            "/api/v1/investigations",
            json={
                "dataset_version_id": upload["version"]["id"],
                "user_request": "why?",
                "task_type": "binary_classification",
                "target": "churn",
            },
            headers=headers,
        ).json()
        yield headers, created["id"]
    finally:
        engine.dispose()


def test_the_owner_can_read_their_runs(api: TestClient, owned_investigation) -> None:
    headers, investigation_id = owned_investigation
    response = api.get(f"/api/v1/investigations/{investigation_id}/runs", headers=headers)
    assert response.status_code == 200
    assert response.json()["totals"]["llm_calls"] == 0


def test_another_user_gets_the_same_404_as_for_a_missing_investigation(
    api: TestClient, login, owned_investigation
) -> None:
    _owner, investigation_id = owned_investigation
    intruder = login("intruder@example.com")

    foreign = api.get(f"/api/v1/investigations/{investigation_id}/runs", headers=intruder)
    missing = api.get(f"/api/v1/investigations/{uuid4()}/runs", headers=intruder)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_runs_require_authentication(api: TestClient, owned_investigation) -> None:
    _headers, investigation_id = owned_investigation
    assert api.get(f"/api/v1/investigations/{investigation_id}/runs").status_code == 401


def test_there_is_no_way_to_write_a_run_over_http(api: TestClient, owned_investigation) -> None:
    """A cost ledger a client could append to would be one nobody can believe."""
    headers, investigation_id = owned_investigation
    for method in ("post", "put", "patch", "delete"):
        response = getattr(api, method)(
            f"/api/v1/investigations/{investigation_id}/runs", headers=headers
        )
        assert response.status_code == 405
