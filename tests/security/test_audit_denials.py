"""`threat-model.md` B2, Repudiation: "append-only `audit_logs` for every
state-changing action, **including denials**".

The mitigation's named test, `test_audit_written_on_denied_action`, is the
first one below. The others pin the edges of the same rule: a denial is
recorded for a write and not for a read, it separates a probe for a missing
id from an attempt on a foreign one — for the reviewer only, never for the
client — and the denial commits alone, carrying nothing the refused request
might have staged.
"""

from __future__ import annotations

import io
import json
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.infrastructure.llm.stub import StubLLM
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = pytest.mark.integration

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)
_COMMON = {
    "task_type": "binary_classification",
    "target": "churn",
    "feature_columns": ["tenure", "charges"],
    "validation": {"strategy": "stratified_kfold", "n_splits": 5},
    "metrics": ["pr_auc"],
    "primary_metric": "pr_auc",
}
_PLANS = json.dumps(
    {
        "plans": [
            {**_COMMON, "model": {"model_key": "majority_class_baseline"}, "is_baseline": True},
            {**_COMMON, "model": {"model_key": "logistic_regression"}},
        ]
    }
)


def _denials(url: str) -> list[dict[str, Any]]:
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            result = connection.execute(
                text(
                    "SELECT actor_user_id, action, resource_type, resource_id, metadata "
                    "FROM audit_logs WHERE result = 'DENIED' ORDER BY created_at"
                )
            )
            return [dict(row._mapping) for row in result]
    finally:
        engine.dispose()


@pytest.fixture
def victim(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    """Alice's project, dataset and proposed plans, built through the real
    API and a real (stubbed) worker."""
    headers = login("alice@example.com")
    engine = create_engine(migrated_postgres_url)
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings, engine=engine, llm=StubLLM([_PLANS]), sandbox=InProcessSandbox()
        ),
        worker_id="denial-worker",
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
        worker.run_once()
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
        worker.run_once()
        worker.run_once()
        plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
        yield {
            "headers": headers,
            "project_id": project["id"],
            "dataset_id": upload["dataset"]["id"],
            "dataset_version_id": upload["version"]["id"],
            "candidate": next(p["id"] for p in plans if not p["spec"]["is_baseline"]),
        }
    finally:
        engine.dispose()


def _mallory(api: TestClient, login) -> tuple[dict[str, str], UUID]:  # type: ignore[no-untyped-def]
    headers = login("mallory@example.com")
    return headers, UUID(api.get("/api/v1/auth/me", headers=headers).json()["id"])


def test_audit_written_on_denied_action(
    api: TestClient, login, victim, migrated_postgres_url: str
) -> None:
    """Mallory tries to approve Alice's plan. She gets the same 404 as for a
    plan that does not exist, Alice's plan is untouched — and there is now a
    permanent record that Mallory tried."""
    headers, mallory_id = _mallory(api, login)

    response = api.post(f"/api/v1/plans/{victim['candidate']}/approve", headers=headers)
    assert response.status_code == 404

    [denial] = _denials(migrated_postgres_url)
    assert denial["action"] == "plan.approve"
    assert denial["actor_user_id"] == mallory_id
    assert denial["resource_id"] == UUID(victim["candidate"])
    assert denial["metadata"] == {"reason": "foreign"}

    plan = api.get(f"/api/v1/plans/{victim['candidate']}", headers=victim["headers"]).json()
    assert plan["status"] == "PROPOSED"


@pytest.mark.parametrize(
    ("action", "path", "body"),
    [
        ("plan.reject", "/api/v1/plans/{candidate}/reject", None),
        (
            "plan.revise",
            "/api/v1/plans/{candidate}/revise",
            {"requested_change": "x", "reason": "y"},
        ),
    ],
)
def test_every_mutating_plan_verb_records_its_denial(
    api: TestClient, login, victim, migrated_postgres_url: str, action, path, body
) -> None:
    headers, _ = _mallory(api, login)
    response = api.post(path.format(candidate=victim["candidate"]), json=body, headers=headers)
    assert response.status_code == 404
    assert [d["action"] for d in _denials(migrated_postgres_url)] == [action]


def test_a_foreign_upload_and_investigation_are_recorded(
    api: TestClient, login, victim, migrated_postgres_url: str
) -> None:
    headers, _ = _mallory(api, login)
    api.post(
        f"/api/v1/projects/{victim['project_id']}/datasets",
        files={"file": ("x.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    api.post(
        f"/api/v1/datasets/{victim['dataset_id']}/versions",
        files={"file": ("x.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": victim["dataset_version_id"],
            "user_request": "mine now",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    )
    assert [d["action"] for d in _denials(migrated_postgres_url)] == [
        "dataset.upload",
        "dataset.upload_version",
        "investigation.create",
    ]


def test_a_probe_for_a_missing_id_is_told_apart_from_a_foreign_one_in_the_row_only(
    api: TestClient, login, victim, migrated_postgres_url: str
) -> None:
    """Enumeration shows up as a run of `not_found` denials from one actor;
    the client, meanwhile, learns nothing — both responses are identical."""
    headers, _ = _mallory(api, login)
    foreign = api.post(f"/api/v1/plans/{victim['candidate']}/approve", headers=headers)
    missing = api.post(f"/api/v1/plans/{uuid4()}/approve", headers=headers)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]
    assert [d["metadata"]["reason"] for d in _denials(migrated_postgres_url)] == [
        "foreign",
        "not_found",
    ]


def test_a_refused_read_is_not_audited(
    api: TestClient, login, victim, migrated_postgres_url: str
) -> None:
    """The threat model asks for state-changing actions. Auditing every 404
    on a GET would bury the refusals that matter under the ones that do not."""
    headers, _ = _mallory(api, login)
    assert api.get(f"/api/v1/plans/{victim['candidate']}", headers=headers).status_code == 404
    assert _denials(migrated_postgres_url) == []
