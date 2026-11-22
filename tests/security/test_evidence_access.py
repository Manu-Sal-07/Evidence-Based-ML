"""Who can read an investigation's evidence graph.

CLAUDE.md §8: a PR adding an endpoint without an authorization test does not
merge. Week 10 adds two, and both return rows that describe somebody's data —
column names, class balance, leakage findings, model scores — so an IDOR here
leaks the shape of another tenant's dataset, not just its existence.

The investigation these tests read is built through the real API and a real
profiling job rather than inserted by hand, because the authorization path
walks investigation -> project -> owner, and a row conjured with the right
`project_id` would test that walk against data that agrees with it by
construction.
"""

from __future__ import annotations

import io
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.infrastructure.llm.stub import StubLLM
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = [pytest.mark.security, pytest.mark.integration]

CSV = "tenure,charges,churn\n" + "\n".join(f"{i % 60},{i}.5,{i % 2}" for i in range(120)) + "\n"


@pytest.fixture
def victims_investigation(api: TestClient, login, app_settings):  # type: ignore[no-untyped-def]
    """One profiled dataset and one investigation, owned by the victim."""
    headers = login("victim@example.com")
    engine = create_engine(app_settings.database_url)
    try:
        worker = Worker(
            engine=engine,
            registry=build_registry(
                settings=app_settings,
                engine=engine,
                llm=StubLLM([]),
                sandbox=InProcessSandbox(),
            ),
            worker_id="evidence-authz-worker",
            poll_interval_seconds=0.01,
            heartbeat_interval_seconds=0.5,
            lease_seconds=30,
        )

        project = api.post("/api/v1/projects", json={"name": "private"}, headers=headers)
        api.post(
            f"/api/v1/projects/{project.json()['id']}/datasets",
            files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
            headers=headers,
        )
        worker.run_once()  # profile_dataset

        with engine.begin() as connection:
            version_id = connection.execute(
                text("SELECT id FROM dataset_versions LIMIT 1")
            ).scalar_one()

        created = api.post(
            "/api/v1/investigations",
            json={
                "dataset_version_id": str(version_id),
                "user_request": "what drives churn?",
                "task_type": "binary_classification",
                "target": "churn",
            },
            headers=headers,
        )
        assert created.status_code == 202, created.text
        return {"headers": headers, "investigation_id": created.json()["id"]}
    finally:
        engine.dispose()


def test_the_owner_can_read_their_own_evidence_graph(api, victims_investigation) -> None:
    """An empty graph is still a 200.

    Nothing has been executed yet, so there is no evidence — and "you may look
    and there is nothing here" must be distinguishable from "you may not
    look", or the next two tests prove nothing.
    """
    investigation_id = victims_investigation["investigation_id"]
    headers = victims_investigation["headers"]

    evidence = api.get(f"/api/v1/investigations/{investigation_id}/evidence", headers=headers)
    claims = api.get(f"/api/v1/investigations/{investigation_id}/claims", headers=headers)

    assert evidence.status_code == 200
    assert evidence.json() == []
    assert claims.status_code == 200
    assert claims.json() == []


def test_another_user_cannot_read_the_evidence_graph(api, login, victims_investigation) -> None:
    attacker = login("attacker@example.com")
    investigation_id = victims_investigation["investigation_id"]

    evidence = api.get(f"/api/v1/investigations/{investigation_id}/evidence", headers=attacker)
    claims = api.get(f"/api/v1/investigations/{investigation_id}/claims", headers=attacker)

    # 404, not 403. threat-model.md §69: a 403 confirms the row exists, which
    # turns an id probe into an enumeration oracle.
    assert evidence.status_code == 404
    assert claims.status_code == 404
    assert evidence.json()["error"]["code"] == "not_found"


def test_a_foreign_investigation_is_indistinguishable_from_a_missing_one(
    api, login, victims_investigation
) -> None:
    attacker = login("attacker@example.com")
    real_but_foreign = victims_investigation["investigation_id"]

    foreign = api.get(f"/api/v1/investigations/{real_but_foreign}/evidence", headers=attacker)
    missing = api.get(f"/api/v1/investigations/{uuid.uuid4()}/evidence", headers=attacker)

    assert foreign.status_code == missing.status_code
    assert foreign.json()["error"]["code"] == missing.json()["error"]["code"]
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_both_evidence_routes_require_authentication(api, victims_investigation) -> None:
    investigation_id = victims_investigation["investigation_id"]

    assert api.get(f"/api/v1/investigations/{investigation_id}/evidence").status_code == 401
    assert api.get(f"/api/v1/investigations/{investigation_id}/claims").status_code == 401


def test_the_kind_filter_cannot_be_used_to_probe_another_investigation(
    api, login, victims_investigation
) -> None:
    """Authorization happens before the filter, not after it.

    A filter applied first and authorized second is the classic ordering bug:
    the empty list for a foreign investigation would look identical to a
    legitimate empty result, and a non-empty one would leak. The service
    authorizes, then the route filters what it was allowed to have.
    """
    attacker = login("attacker@example.com")

    response = api.get(
        f"/api/v1/investigations/{victims_investigation['investigation_id']}/evidence",
        params={"kind": "MODEL_COMPARISON"},
        headers=attacker,
    )

    assert response.status_code == 404
