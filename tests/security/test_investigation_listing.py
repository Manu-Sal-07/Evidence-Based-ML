"""Who can list a project's investigations.

CLAUDE.md §8: a PR adding an endpoint without an authorization test does not
merge. `GET /api/v1/projects/{project_id}/investigations` is week 12's
addition — the frontend's project detail page needed a way to show past
investigations, and none existed (only "read one by id" did). It follows
`DatasetService.list_for_project`'s exact ownership-then-list shape, so these
tests mirror `test_evidence_access.py`'s.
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
def victims_project_with_investigation(api: TestClient, login, app_settings):  # type: ignore[no-untyped-def]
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
            worker_id="investigation-listing-authz-worker",
            poll_interval_seconds=0.01,
            heartbeat_interval_seconds=0.5,
            lease_seconds=30,
        )

        project = api.post("/api/v1/projects", json={"name": "private"}, headers=headers)
        project_id = project.json()["id"]
        api.post(
            f"/api/v1/projects/{project_id}/datasets",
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
        return {
            "headers": headers,
            "project_id": project_id,
            "investigation_id": created.json()["id"],
        }
    finally:
        engine.dispose()


def test_the_owner_can_list_their_own_investigations(
    api, victims_project_with_investigation
) -> None:
    project_id = victims_project_with_investigation["project_id"]
    headers = victims_project_with_investigation["headers"]

    response = api.get(f"/api/v1/projects/{project_id}/investigations", headers=headers)

    assert response.status_code == 200
    ids = [row["id"] for row in response.json()]
    assert ids == [victims_project_with_investigation["investigation_id"]]


def test_another_user_cannot_list_a_foreign_projects_investigations(
    api, login, victims_project_with_investigation
) -> None:
    attacker = login("attacker@example.com")
    project_id = victims_project_with_investigation["project_id"]

    response = api.get(f"/api/v1/projects/{project_id}/investigations", headers=attacker)

    # 404, not 403 or an empty list: threat-model.md §69's rule applies here
    # exactly as it does to a single resource — an empty 200 would still
    # confirm the project exists and simply has no investigations, which is
    # information about someone else's account the attacker is not owed.
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_a_foreign_project_is_indistinguishable_from_a_missing_one(
    api, login, victims_project_with_investigation
) -> None:
    attacker = login("attacker@example.com")
    real_but_foreign = victims_project_with_investigation["project_id"]

    foreign = api.get(f"/api/v1/projects/{real_but_foreign}/investigations", headers=attacker)
    missing = api.get(f"/api/v1/projects/{uuid.uuid4()}/investigations", headers=attacker)

    assert foreign.status_code == missing.status_code
    assert foreign.json()["error"]["code"] == missing.json()["error"]["code"]
    assert foreign.json()["error"]["message"] == missing.json()["error"]["message"]


def test_listing_investigations_requires_authentication(
    api, victims_project_with_investigation
) -> None:
    project_id = victims_project_with_investigation["project_id"]

    assert api.get(f"/api/v1/projects/{project_id}/investigations").status_code == 401
