"""Who can read the Skeptic's reports and an investigation's decision.

CLAUDE.md §8: a PR adding an endpoint without an authorization test does not
merge. Week 11 adds two more, and both return rows that describe somebody's
model's performance and the reasoning behind a recommendation — an IDOR here
leaks whether another tenant's experiment worked, not just that it ran.

Same construction as `test_evidence_access.py`, for the same reason: built
through the real API and a real profiling job, because the authorization path
walks investigation -> project -> owner, and a row conjured with the right
ids would test that walk against data that agrees with it by construction.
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
            worker_id="skeptic-authz-worker",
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


def test_the_owner_can_read_their_own_reports_and_decision(api, victims_investigation) -> None:
    """No execution has run yet, so there is nothing to report — and "you may
    look and there is nothing here" must be distinguishable from "you may not
    look", or the next tests prove nothing."""
    investigation_id = victims_investigation["investigation_id"]
    headers = victims_investigation["headers"]

    reports = api.get(f"/api/v1/investigations/{investigation_id}/skeptic-reports", headers=headers)
    decision = api.get(f"/api/v1/investigations/{investigation_id}/decision", headers=headers)

    assert reports.status_code == 200
    assert reports.json() == []
    assert decision.status_code == 200
    assert decision.json() is None


def test_another_user_cannot_read_the_reports_or_the_decision(
    api, login, victims_investigation
) -> None:
    attacker = login("attacker@example.com")
    investigation_id = victims_investigation["investigation_id"]

    reports = api.get(
        f"/api/v1/investigations/{investigation_id}/skeptic-reports", headers=attacker
    )
    decision = api.get(f"/api/v1/investigations/{investigation_id}/decision", headers=attacker)

    # 404, not 403. threat-model.md §69: a 403 confirms the row exists, which
    # turns an id probe into an enumeration oracle.
    assert reports.status_code == 404
    assert decision.status_code == 404
    assert reports.json()["error"]["code"] == "not_found"
    assert decision.json()["error"]["code"] == "not_found"


def test_a_foreign_investigation_is_indistinguishable_from_a_missing_one(
    api, login, victims_investigation
) -> None:
    attacker = login("attacker@example.com")
    real_but_foreign = victims_investigation["investigation_id"]

    foreign = api.get(
        f"/api/v1/investigations/{real_but_foreign}/skeptic-reports", headers=attacker
    )
    missing = api.get(f"/api/v1/investigations/{uuid.uuid4()}/skeptic-reports", headers=attacker)

    assert foreign.status_code == missing.status_code
    assert foreign.json()["error"]["code"] == missing.json()["error"]["code"]
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_both_routes_require_authentication(api, victims_investigation) -> None:
    investigation_id = victims_investigation["investigation_id"]

    assert api.get(f"/api/v1/investigations/{investigation_id}/skeptic-reports").status_code == 401
    assert api.get(f"/api/v1/investigations/{investigation_id}/decision").status_code == 401


def test_neither_route_accepts_a_write(api, victims_investigation) -> None:
    """Both rows are derived, never submitted — the same control §16 applies
    to `evidence` and `claims`, extended to the report and the decision."""
    investigation_id = victims_investigation["investigation_id"]
    headers = victims_investigation["headers"]

    reports_write = api.post(
        f"/api/v1/investigations/{investigation_id}/skeptic-reports",
        json={"verdict": "SUPPORTED"},
        headers=headers,
    )
    decision_write = api.post(
        f"/api/v1/investigations/{investigation_id}/decision",
        json={"recommendation": "ship it"},
        headers=headers,
    )

    assert reports_write.status_code == 405
    assert decision_write.status_code == 405
