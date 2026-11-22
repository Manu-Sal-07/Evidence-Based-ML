"""`GET /api/v1/jobs/{job_id}` — `01 roadmap.md` 15.4, against real Postgres
and the real job registry.

A job has no `user_id` of its own (`domain/jobs.py`: `payload` is ids only,
and which id depends on `type`), so `JobReadService` resolves ownership by
walking from whatever id the row actually carries. Every member of
`JOB_TYPES` gets its own case here — a payload-shape assumption that is
wrong for one job type is an IDOR, not a typo, and the codebase's own
convention (`tests/security/test_idor.py`) is that every resource type gets
its own exercised case rather than one representative example standing in
for all of them.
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
def jobs_of_every_type(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    """One real job of every `JOB_TYPES` member, all belonging to one owner,
    driven through the real API and the real worker registry — not seeded
    by hand, for the same reason week 12.5's leakage gap was found: a row
    inserted directly proves nothing about which code path a real request
    takes to create one.
    """
    headers = login("job-owner@example.com")
    engine = create_engine(migrated_postgres_url)
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings, engine=engine, llm=StubLLM([_PLANS]), sandbox=InProcessSandbox()
        ),
        worker_id="jobs-route-worker",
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
        profile_job_id = upload["job_id"]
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
        detect_leakage_job_id = created["job_id"]
        worker.run_once()  # detect_leakage -> chains run_investigation

        with engine.begin() as connection:
            run_investigation_job_id = connection.execute(
                text("SELECT id FROM jobs WHERE type = 'run_investigation'")
            ).scalar_one()
        worker.run_once()  # run_investigation -> PROPOSED plans

        plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
        candidate = next(p["id"] for p in plans if not p["spec"]["is_baseline"])

        revise = api.post(
            f"/api/v1/plans/{candidate}/revise",
            json={"requested_change": "drop charges", "reason": "noisy"},
            headers=headers,
        ).json()
        revise_plan_job_id = revise["job_id"]

        approved = api.post(f"/api/v1/plans/{candidate}/approve", headers=headers).json()
        resume_investigation_job_id = approved["job_id"]

        yield {
            "headers": headers,
            "profile_dataset": profile_job_id,
            "detect_leakage": detect_leakage_job_id,
            "run_investigation": run_investigation_job_id,
            "revise_plan": revise_plan_job_id,
            "resume_investigation": resume_investigation_job_id,
        }
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "job_type",
    [
        "profile_dataset",
        "detect_leakage",
        "run_investigation",
        "revise_plan",
        "resume_investigation",
    ],
)
def test_the_owner_can_read_every_job_type(
    api: TestClient, jobs_of_every_type, job_type: str
) -> None:
    headers = jobs_of_every_type["headers"]
    job_id = jobs_of_every_type[job_type]
    response = api.get(f"/api/v1/jobs/{job_id}", headers=headers)
    assert response.status_code == 200, response.text
    assert response.json()["type"] == job_type


@pytest.mark.parametrize(
    "job_type",
    [
        "profile_dataset",
        "detect_leakage",
        "run_investigation",
        "revise_plan",
        "resume_investigation",
    ],
)
def test_a_foreign_job_of_every_type_is_indistinguishable_from_missing(
    api: TestClient, login, jobs_of_every_type, job_type: str
) -> None:
    intruder = login("job-intruder@example.com")
    job_id = jobs_of_every_type[job_type]

    foreign = api.get(f"/api/v1/jobs/{job_id}", headers=intruder)
    missing = api.get(f"/api/v1/jobs/{uuid4()}", headers=intruder)

    assert foreign.status_code == missing.status_code == 404
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_jobs_require_authentication(api: TestClient, jobs_of_every_type) -> None:
    job_id = jobs_of_every_type["profile_dataset"]
    assert api.get(f"/api/v1/jobs/{job_id}").status_code == 401


def test_there_is_no_way_to_write_a_job_over_http(api: TestClient, jobs_of_every_type) -> None:
    """The worker owns every write to a job row. A client that could PATCH
    one could, for instance, resurrect a DEAD job or forge `attempts`."""
    headers = jobs_of_every_type["headers"]
    job_id = jobs_of_every_type["profile_dataset"]
    for method in ("post", "put", "patch", "delete"):
        response = getattr(api, method)(f"/api/v1/jobs/{job_id}", headers=headers)
        assert response.status_code == 405
