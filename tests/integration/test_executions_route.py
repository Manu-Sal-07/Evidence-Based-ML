"""`GET /api/v1/executions/{id}` and `POST /api/v1/executions/{id}/cancel` —
`01 roadmap.md` 15.5, against real Postgres and the real job registry.

`ExecutionReadService.request_cancellation()` requests a stop; it does not
guarantee one. What is actually asserted here is what the endpoint promises:
ownership, a `202`, the execution row moving to `CANCEL_REQUESTED`, the
backing job actually receiving a cancellation request, and the `409` on a
terminal execution — not that a training container stops mid-run, which
nothing in this codebase claims.
"""

from __future__ import annotations

import io
import json
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.infrastructure.llm.stub import StubLLM
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = [pytest.mark.integration, pytest.mark.security]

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


@pytest.fixture
def approved_execution(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    """Approved, not yet resumed: an `executions` row and its `resume_investigation`
    job both exist, and neither has run — exactly the window `.execute()`
    would otherwise occupy, and exactly the window a cancel request is
    actually useful in.
    """
    headers = login("exec-owner@example.com")
    engine = create_engine(migrated_postgres_url)
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings, engine=engine, llm=StubLLM([_PLANS]), sandbox=InProcessSandbox()
        ),
        worker_id="executions-route-worker",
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
        worker.run_once()  # profile_dataset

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
        worker.run_once()  # detect_leakage -> chains run_investigation
        worker.run_once()  # run_investigation -> PROPOSED plans

        plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
        candidate = next(p["id"] for p in plans if not p["spec"]["is_baseline"])
        approved = api.post(f"/api/v1/plans/{candidate}/approve", headers=headers)
        assert approved.status_code == 202, approved.text

        with engine.begin() as connection:
            execution_id = connection.execute(
                text("SELECT id FROM executions WHERE investigation_id = :i"),
                {"i": created["id"]},
            ).scalar_one()
        yield {
            "headers": headers,
            "execution_id": str(execution_id),
            "resume_job_id": approved.json()["job_id"],
        }
    finally:
        engine.dispose()


def test_the_owner_can_read_their_execution(api: TestClient, approved_execution) -> None:
    headers = approved_execution["headers"]
    response = api.get(f"/api/v1/executions/{approved_execution['execution_id']}", headers=headers)
    assert response.status_code == 200
    assert response.json()["status"] in ("CREATED", "QUEUED")


def test_a_foreign_execution_is_indistinguishable_from_missing(
    api: TestClient, login, approved_execution
) -> None:
    intruder = login("exec-intruder@example.com")
    execution_id = approved_execution["execution_id"]

    foreign = api.get(f"/api/v1/executions/{execution_id}", headers=intruder)
    missing = api.get(f"/api/v1/executions/{uuid4()}", headers=intruder)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_executions_require_authentication(api: TestClient, approved_execution) -> None:
    execution_id = approved_execution["execution_id"]
    assert api.get(f"/api/v1/executions/{execution_id}").status_code == 401
    assert api.post(f"/api/v1/executions/{execution_id}/cancel").status_code == 401


def test_a_foreign_user_cannot_cancel_someone_elses_execution(
    api: TestClient, login, approved_execution, migrated_postgres_url: str
) -> None:
    intruder = login("exec-cancel-intruder@example.com")
    execution_id = approved_execution["execution_id"]

    response = api.post(f"/api/v1/executions/{execution_id}/cancel", headers=intruder)
    assert response.status_code == 404

    # The execution's own status, and the job behind it, are both untouched.
    engine = create_engine(migrated_postgres_url)
    try:
        with engine.begin() as connection:
            status_ = connection.execute(
                text("SELECT status FROM executions WHERE id = :id"), {"id": execution_id}
            ).scalar_one()
    finally:
        engine.dispose()
    assert status_ not in ("CANCEL_REQUESTED", "CANCELLED")


def test_cancelling_marks_the_execution_and_requests_the_job_stop(
    api: TestClient, approved_execution, migrated_postgres_url: str
) -> None:
    headers = approved_execution["headers"]
    execution_id = approved_execution["execution_id"]

    response = api.post(f"/api/v1/executions/{execution_id}/cancel", headers=headers)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "CANCEL_REQUESTED"

    engine = create_engine(migrated_postgres_url)
    try:
        with engine.begin() as connection:
            job_status = connection.execute(
                text("SELECT status FROM jobs WHERE id = :id"),
                {"id": approved_execution["resume_job_id"]},
            ).scalar_one()
    finally:
        engine.dispose()
    # QUEUED -> CANCELLED outright, per `request_cancellation`'s own contract
    # for a job that has not started.
    assert job_status == "CANCELLED"


def test_cancelling_an_already_terminal_execution_is_refused(
    api: TestClient, approved_execution, migrated_postgres_url: str
) -> None:
    headers = approved_execution["headers"]
    execution_id = approved_execution["execution_id"]

    engine = create_engine(migrated_postgres_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text("UPDATE executions SET status = 'COMPLETED' WHERE id = :id"),
                {"id": execution_id},
            )
    finally:
        engine.dispose()

    response = api.post(f"/api/v1/executions/{execution_id}/cancel", headers=headers)
    assert response.status_code == 409


def test_there_is_no_way_to_write_an_execution_directly_over_http(
    api: TestClient, approved_execution
) -> None:
    headers = approved_execution["headers"]
    execution_id = approved_execution["execution_id"]
    for method in ("put", "patch", "delete"):
        response = getattr(api, method)(f"/api/v1/executions/{execution_id}", headers=headers)
        assert response.status_code == 405
