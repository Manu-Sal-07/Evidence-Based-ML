"""`audit_logs` against real Postgres, through the real API.

`01 roadmap.md` 14.2/14.3 and `threat-model.md` B2's Repudiation row. Every
audited action in `domain/entities.py::AuditAction` is exercised here by the
HTTP call a user would make, and the row is read back with raw SQL — not
through the application — so the assertion is about what the database holds,
not about what the code believes it wrote.

Denials of another user's resources are in `tests/security/test_audit_denials.py`,
where the threat model names them.
"""

from __future__ import annotations

import io
import json
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from app.infrastructure.llm.stub import StubLLM
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = pytest.mark.integration

COOKIE = "refresh_token"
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


def _rows(url: str, action: str) -> list[dict[str, Any]]:
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            result = connection.execute(
                text(
                    "SELECT actor_user_id, action, resource_type, resource_id, result, "
                    "correlation_id, metadata FROM audit_logs WHERE action = :action "
                    "ORDER BY created_at"
                ),
                {"action": action},
            )
            return [dict(row._mapping) for row in result]
    finally:
        engine.dispose()


def _user_id(api: TestClient, headers: dict[str, str]) -> UUID:
    return UUID(api.get("/api/v1/auth/me", headers=headers).json()["id"])


# --- authentication -----------------------------------------------------------


def test_register_and_login_are_recorded_against_the_user(
    api: TestClient, login, migrated_postgres_url: str
) -> None:
    headers = login("audited@example.com")
    user_id = _user_id(api, headers)

    [register] = _rows(migrated_postgres_url, "auth.register")
    [signed_in] = _rows(migrated_postgres_url, "auth.login")
    for row in (register, signed_in):
        assert row["result"] == "SUCCESS"
        assert row["actor_user_id"] == user_id
        assert row["resource_id"] == user_id


def test_a_wrong_password_is_a_denial_against_the_account_with_no_actor(
    api: TestClient, login, password: str, migrated_postgres_url: str
) -> None:
    """Whoever typed the wrong password has not proven who they are — that
    is what just failed — so they are not recorded as the actor."""
    headers = login("target@example.com")
    user_id = _user_id(api, headers)

    response = api.post(
        "/api/v1/auth/login", json={"email": "target@example.com", "password": "wrong-guess-123"}
    )
    assert response.status_code == 401

    [denied] = [r for r in _rows(migrated_postgres_url, "auth.login") if r["result"] == "DENIED"]
    assert denied["actor_user_id"] is None
    assert denied["resource_id"] == user_id
    assert denied["metadata"] == {"reason": "wrong_password"}


def test_an_unknown_email_is_recorded_without_storing_the_email(
    api: TestClient, migrated_postgres_url: str
) -> None:
    """Recorded so both failure paths pay for the same commit (no timing
    oracle); stored without the typed text, which is sometimes a password
    entered into the wrong field."""
    typed = "nobody-by-this-name@example.com"
    response = api.post("/api/v1/auth/login", json={"email": typed, "password": "whatever-123"})
    assert response.status_code == 401

    [denied] = _rows(migrated_postgres_url, "auth.login")
    assert denied["result"] == "DENIED"
    assert denied["resource_id"] is None
    assert denied["metadata"] == {"reason": "unknown_account"}
    assert typed not in json.dumps(denied, default=str)


def test_the_client_cannot_tell_the_two_failures_apart(api: TestClient, login) -> None:
    """The audit row knows the reason; the response must not."""
    login("someone@example.com")
    wrong = api.post(
        "/api/v1/auth/login", json={"email": "someone@example.com", "password": "nope-nope-1"}
    )
    unknown = api.post(
        "/api/v1/auth/login", json={"email": "no-one@example.com", "password": "nope-nope-1"}
    )
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_a_replayed_refresh_token_is_recorded_as_a_security_event(
    api: TestClient, login, migrated_postgres_url: str
) -> None:
    headers = login("victim@example.com")
    user_id = _user_id(api, headers)
    stolen = api.cookies.get(COOKIE)
    assert api.post("/api/v1/auth/refresh").status_code == 200

    api.cookies.set(COOKIE, stolen, path="/api/v1/auth")
    assert api.post("/api/v1/auth/refresh").status_code == 401

    # Committed with the family revocation, although the request failed.
    [event] = _rows(migrated_postgres_url, "auth.refresh_reuse_detected")
    assert event["resource_id"] == user_id
    assert event["actor_user_id"] is None
    assert "family_id" in event["metadata"]


# --- the resource lifecycle ---------------------------------------------------


@pytest.fixture
def planned(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    """Upload, profile, investigate and plan through the real API and worker."""
    headers = login("lifecycle@example.com")
    engine = create_engine(migrated_postgres_url)
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings,
            engine=engine,
            llm=StubLLM([_PLANS]),
            sandbox=InProcessSandbox(),
        ),
        worker_id="audit-worker",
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
        )
        assert upload.status_code == 202, upload.text
        worker.run_once()  # profile_dataset

        created = api.post(
            "/api/v1/investigations",
            json={
                "dataset_version_id": upload.json()["version"]["id"],
                "user_request": "what drives churn?",
                "task_type": "binary_classification",
                "target": "churn",
            },
            headers=headers,
        )
        assert created.status_code == 202, created.text
        worker.run_once()  # detect_leakage -> chains run_investigation
        worker.run_once()  # run_investigation -> PROPOSED plans

        plans = api.get(
            f"/api/v1/investigations/{created.json()['id']}/plans", headers=headers
        ).json()
        yield {
            "headers": headers,
            "user_id": _user_id(api, headers),
            "upload": upload,
            "dataset_id": upload.json()["dataset"]["id"],
            "investigation_id": UUID(created.json()["id"]),
            "candidate": next(p["id"] for p in plans if not p["spec"]["is_baseline"]),
            "baseline": next(p["id"] for p in plans if p["spec"]["is_baseline"]),
        }
    finally:
        engine.dispose()


def test_an_upload_row_shares_the_requests_correlation_id(
    planned, migrated_postgres_url: str
) -> None:
    """One id joins the audit row to every log line for the same request."""
    [row] = _rows(migrated_postgres_url, "dataset.upload")
    assert row["result"] == "SUCCESS"
    assert row["actor_user_id"] == planned["user_id"]
    assert row["correlation_id"] == planned["upload"].headers["x-request-id"]
    assert len(row["metadata"]["checksum_sha256"]) == 64


def test_a_new_dataset_version_is_recorded(
    api: TestClient, planned, migrated_postgres_url: str
) -> None:
    response = api.post(
        f"/api/v1/datasets/{planned['dataset_id']}/versions",
        files={"file": ("data.csv", io.BytesIO(CSV.encode()), "text/csv")},
        headers=planned["headers"],
    )
    assert response.status_code == 202, response.text

    [row] = _rows(migrated_postgres_url, "dataset.upload_version")
    assert row["metadata"]["version"] == 2


def test_creating_an_investigation_is_recorded(planned, migrated_postgres_url: str) -> None:
    [row] = _rows(migrated_postgres_url, "investigation.create")
    assert row["resource_id"] == planned["investigation_id"]
    assert row["actor_user_id"] == planned["user_id"]


def test_approve_reject_and_revise_are_each_recorded(
    api: TestClient, planned, migrated_postgres_url: str
) -> None:
    headers = planned["headers"]
    revise = api.post(
        f"/api/v1/plans/{planned['candidate']}/revise",
        json={"requested_change": "drop charges", "reason": "noisy"},
        headers=headers,
    )
    assert revise.status_code == 202, revise.text
    assert api.post(f"/api/v1/plans/{planned['baseline']}/reject", headers=headers).is_success
    assert api.post(f"/api/v1/plans/{planned['candidate']}/approve", headers=headers).is_success

    for action, plan in (
        ("plan.revise", planned["candidate"]),
        ("plan.reject", planned["baseline"]),
        ("plan.approve", planned["candidate"]),
    ):
        [row] = _rows(migrated_postgres_url, action)
        assert row["result"] == "SUCCESS"
        assert row["resource_id"] == UUID(plan)
        assert row["actor_user_id"] == planned["user_id"]


def test_a_revision_request_records_the_job_not_the_users_text(
    api: TestClient, planned, migrated_postgres_url: str
) -> None:
    """Free text in an append-only table could never be removed again."""
    secret_ish = "drop the column named after our biggest customer"
    api.post(
        f"/api/v1/plans/{planned['candidate']}/revise",
        json={"requested_change": secret_ish, "reason": "legal asked"},
        headers=planned["headers"],
    )
    [row] = _rows(migrated_postgres_url, "plan.revise")
    assert set(row["metadata"]) == {"job_id"}


def test_a_refused_action_leaves_no_success_row(
    api: TestClient, planned, migrated_postgres_url: str
) -> None:
    """Approving twice is a 409. The second attempt must not be recorded as
    an approval: the row and the change it describes commit together, or
    neither does."""
    headers = planned["headers"]
    assert api.post(f"/api/v1/plans/{planned['candidate']}/approve", headers=headers).is_success
    again = api.post(f"/api/v1/plans/{planned['candidate']}/approve", headers=headers)
    assert again.status_code == 409

    assert len(_rows(migrated_postgres_url, "plan.approve")) == 1


# --- append-only, in the database ---------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE audit_logs SET result = 'SUCCESS'",
        "DELETE FROM audit_logs",
        "TRUNCATE audit_logs",
    ],
)
def test_the_table_refuses_to_be_rewritten(
    api: TestClient, login, migrated_postgres_url: str, statement: str
) -> None:
    """Not a convention the application follows — a trigger the database
    enforces, against every path including ones that skip the ORM."""
    login("append-only@example.com")
    engine = create_engine(migrated_postgres_url)
    try:
        with pytest.raises(DBAPIError, match="append-only"), engine.begin() as connection:
            connection.execute(text(statement))
        with engine.begin() as connection:
            assert connection.execute(text("SELECT count(*) FROM audit_logs")).scalar_one() >= 2
    finally:
        engine.dispose()
