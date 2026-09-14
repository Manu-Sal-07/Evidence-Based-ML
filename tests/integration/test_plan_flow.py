"""Plans and approval against real Postgres.

The constraints are the subject. `data-model.md` argues that plan immutability
belongs in a trigger rather than in application code precisely because
application code is not the only thing that writes to the database — so the
tests that matter here bypass the service entirely and go at the table with
raw SQL, which is what an admin console or a 2 a.m. `psql` session would do.
"""

from __future__ import annotations

import io
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from app.application.profiling import ProfilingService
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox

pytestmark = pytest.mark.integration


CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)


@pytest.fixture
def investigation(api: TestClient, login, migrated_postgres_url: str, app_settings):
    """Upload, profile, open an investigation — the real ordering."""
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    assert upload.status_code == 202, upload.text

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        version_id = connection.execute(
            text("SELECT id FROM dataset_versions LIMIT 1")
        ).scalar_one()
    engine.dispose()

    session = Session(create_engine(migrated_postgres_url), expire_on_commit=False)
    try:
        ProfilingService(
            sandbox=InProcessSandbox(),
            datasets=SqlAlchemyDatasetRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            object_store=S3ObjectStore(app_settings),
            uow=SqlAlchemyUnitOfWork(session),
        ).profile_version(dataset_version_id=version_id)
    finally:
        session.close()

    created = api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": str(version_id),
            "user_request": "does anything predict churn?",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    )
    # 202, not 201: creating an investigation enqueues the graph run that
    # produces the plans, and that run happens in the worker.
    assert created.status_code == 202, created.text
    return headers, created.json()


def _seed_plan(postgres_url: str, investigation_id: str, *, status: str = "PROPOSED") -> str:
    """Insert a plan and one version directly.

    Week 6 has no HTTP route that creates plans — generating them calls an LLM
    and belongs on the queue — so the approval tests seed the row the way the
    worker will.
    """
    plan_id, version_id = uuid4(), uuid4()
    engine = create_engine(postgres_url)
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO plans (id, investigation_id) VALUES (:id, :inv)"),
            {"id": plan_id, "inv": investigation_id},
        )
        connection.execute(
            text(
                "INSERT INTO plan_versions (id, plan_id, version, spec, status, created_by) "
                'VALUES (:id, :plan, 1, \'{"model": "logistic_regression"}\'::jsonb, '
                ":status, 'planner_agent')"
            ),
            {"id": version_id, "plan": plan_id, "status": status},
        )
    engine.dispose()
    return str(version_id)


# --- investigations -----------------------------------------------------------


def test_creating_an_investigation_stores_a_validated_problem_spec(investigation) -> None:
    _headers, created = investigation

    assert created["status"] == "CREATED"
    assert created["problem_spec"]["target"] == "churn"
    assert created["problem_spec"]["task_type"] == "binary_classification"


def test_an_investigation_needs_a_profile(
    api: TestClient, login, migrated_postgres_url: str
) -> None:
    """The ordering `hld.md` §4.2 establishes, enforced rather than assumed."""
    headers = login()
    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
    api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=headers,
    )
    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        version_id = connection.execute(
            text("SELECT id FROM dataset_versions LIMIT 1")
        ).scalar_one()
    engine.dispose()

    response = api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": str(version_id),
            "user_request": "what drives churn?",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    )
    # 422, not 400: InvalidInputError maps to Unprocessable Entity at the edge
    # (`api/errors.py`). The request was well-formed; its *content* was not.
    assert response.status_code == 422
    assert "profiled" in response.text


def test_an_invalid_target_is_rejected_at_investigation_creation(investigation, api) -> None:
    headers, created = investigation

    response = api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": created["dataset_version_id"],
            "user_request": "x",
            "task_type": "binary_classification",
            "target": "no_such_column",
        },
        headers=headers,
    )
    assert response.status_code == 422


# --- approval -----------------------------------------------------------------


def test_approving_a_plan_version_records_the_approver_and_the_time(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    response = api.post(f"/api/v1/plans/{version_id}/approve", headers=headers)
    assert response.status_code == 202, response.text
    assert response.json()["status"] == "APPROVED"
    assert response.json()["approved_at"] is not None
    # The 202 names the job it accepted. Without this the status code would be
    # the only evidence anything was scheduled, and a 202 that scheduled
    # nothing is precisely the lie week 6 returned 200 to avoid telling.
    assert response.json()["job_id"] is not None

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        approved_by = connection.execute(
            text("SELECT approved_by FROM plan_versions WHERE id = :i"), {"i": version_id}
        ).scalar_one()
    engine.dispose()
    assert approved_by is not None


def test_approving_twice_is_refused_rather_than_silently_rewriting_the_timestamp(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    """A second approval would quietly change *when* a decision was made."""
    headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    assert api.post(f"/api/v1/plans/{version_id}/approve", headers=headers).status_code == 202
    second = api.post(f"/api/v1/plans/{version_id}/approve", headers=headers)
    assert second.status_code == 409


def test_a_rejected_plan_cannot_then_be_approved(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    assert api.post(f"/api/v1/plans/{version_id}/reject", headers=headers).status_code == 200
    assert api.post(f"/api/v1/plans/{version_id}/approve", headers=headers).status_code == 409


def test_another_user_cannot_approve_your_plan(
    api: TestClient, investigation, login, migrated_postgres_url: str
) -> None:
    """Four ownership hops — version, plan, investigation, project — collapsing
    to 404, so approval never confirms that someone else's plan exists."""
    _headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    attacker = login(email="attacker@example.com")
    response = api.post(f"/api/v1/plans/{version_id}/approve", headers=attacker)

    assert response.status_code == 404
    missing = api.post(f"/api/v1/plans/{uuid4()}/approve", headers=attacker)
    # Identical except for the correlation id, which is per-request by design.
    # Comparing the whole body would compare two random hex strings.
    assert response.json()["error"]["code"] == missing.json()["error"]["code"]
    assert response.json()["error"]["message"] == missing.json()["error"]["message"]


def test_plan_endpoints_require_authentication(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    _headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    assert api.post(f"/api/v1/plans/{version_id}/approve").status_code == 401
    assert api.get(f"/api/v1/plans/{version_id}").status_code == 401


# --- the constraints, exercised directly --------------------------------------


def test_approved_without_an_approver_is_unrepresentable(
    investigation, migrated_postgres_url: str
) -> None:
    """`CHECK ((status = 'APPROVED') = (approved_by IS NOT NULL))`.

    Not "prevented by the service layer" — unrepresentable. An audit trail
    whose integrity depends on every future code path remembering to set a
    column is not an audit trail.
    """
    _headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    engine = create_engine(migrated_postgres_url)
    with pytest.raises(IntegrityError, match="plan_versions_approval_check"), engine.begin() as c:
        c.execute(
            text("UPDATE plan_versions SET status = 'APPROVED' WHERE id = :i"),
            {"i": version_id},
        )
    engine.dispose()


def test_an_approved_plan_spec_cannot_be_edited_even_with_raw_sql(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    """The reason immutability is a trigger and not an application check.

    This test does exactly what the application never would: reaches past the
    service and updates the table. A plan whose contents can change after
    approval is a plan nobody approved.
    """
    headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])
    assert api.post(f"/api/v1/plans/{version_id}/approve", headers=headers).status_code == 202

    engine = create_engine(migrated_postgres_url)
    with pytest.raises(DBAPIError, match="cannot modify spec"), engine.begin() as c:
        c.execute(
            text('UPDATE plan_versions SET spec = \'{"model": "evil"}\'::jsonb WHERE id = :i'),
            {"i": version_id},
        )
    engine.dispose()


def test_an_approved_plan_cannot_be_moved_back_to_proposed(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])
    api.post(f"/api/v1/plans/{version_id}/approve", headers=headers)

    engine = create_engine(migrated_postgres_url)
    with pytest.raises(DBAPIError, match="approved and immutable"), engine.begin() as c:
        c.execute(
            text("UPDATE plan_versions SET status = 'PROPOSED' WHERE id = :i"), {"i": version_id}
        )
    engine.dispose()


def test_an_approved_plan_may_still_be_superseded(
    api: TestClient, investigation, migrated_postgres_url: str
) -> None:
    """The one transition still permitted, and the reason a revision can
    replace a plan without anything ever editing an approved row."""
    headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])
    api.post(f"/api/v1/plans/{version_id}/approve", headers=headers)

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        connection.execute(
            text("UPDATE plan_versions SET status = 'SUPERSEDED' WHERE id = :i"),
            {"i": version_id},
        )
        status = connection.execute(
            text("SELECT status FROM plan_versions WHERE id = :i"), {"i": version_id}
        ).scalar_one()
    engine.dispose()
    assert status == "SUPERSEDED"


def test_an_unknown_plan_status_is_refused(investigation, migrated_postgres_url: str) -> None:
    _headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    engine = create_engine(migrated_postgres_url)
    with pytest.raises(IntegrityError, match="plan_versions_status_check"), engine.begin() as c:
        c.execute(
            text("UPDATE plan_versions SET status = 'SORT_OF_APPROVED' WHERE id = :i"),
            {"i": version_id},
        )
    engine.dispose()


def test_an_unknown_plan_author_is_refused(investigation, migrated_postgres_url: str) -> None:
    """ "The agent proposed this" and "a human wrote this" are different
    provenance claims, so the column is a closed set."""
    _headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    engine = create_engine(migrated_postgres_url)
    with pytest.raises(IntegrityError, match="plan_versions_created_by_check"), engine.begin() as c:
        c.execute(
            text("UPDATE plan_versions SET created_by = 'anonymous' WHERE id = :i"),
            {"i": version_id},
        )
    engine.dispose()


def test_the_revision_budget_is_a_database_constraint(
    investigation, migrated_postgres_url: str
) -> None:
    """`data-model.md`: "An agent loop bounded only in Python is bounded only
    until a bug removes the bound; a CHECK cannot be argued with." """
    _headers, created = investigation

    engine = create_engine(migrated_postgres_url)
    with pytest.raises(IntegrityError, match="revision_count_check"), engine.begin() as c:
        c.execute(
            text("UPDATE investigations SET revision_count = 3 WHERE id = :i"),
            {"i": created["id"]},
        )
    engine.dispose()


def test_two_versions_of_one_plan_cannot_share_a_number(
    investigation, migrated_postgres_url: str
) -> None:
    _headers, created = investigation
    version_id = _seed_plan(migrated_postgres_url, created["id"])

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        plan_id = connection.execute(
            text("SELECT plan_id FROM plan_versions WHERE id = :i"), {"i": version_id}
        ).scalar_one()

    with pytest.raises(IntegrityError, match="plan_version_uniq"), engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO plan_versions (id, plan_id, version, spec, status, created_by) "
                "VALUES (:id, :plan, 1, '{}'::jsonb, 'PROPOSED', 'user')"
            ),
            {"id": uuid4(), "plan": plan_id},
        )
    engine.dispose()
