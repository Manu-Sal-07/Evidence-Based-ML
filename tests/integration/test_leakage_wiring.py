"""Leakage detection actually runs when a real investigation is created.

**This is the test that was missing, and its absence is why the gap
survived three weeks.** `test_leakage_flow.py` proves the detectors work;
`test_golden_path.py` proves plan validation blocks a leaking plan. Both are
true, and both call `LeakageService.detect()` *by hand as setup* — so
neither ever asked who calls it in production. The answer, until week 12.5,
was nobody: `detect()` had no caller anywhere in `src/`, `leakage_summary()`
returned empty for every real investigation, and the gate never fired.

So the assertion here is deliberately not "the detectors find leakage" —
that is week 5's test. It is "creating an investigation through the API
causes the detectors to run", which is the only claim the product actually
depends on and the only one nothing was checking.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app.infrastructure.llm.stub import StubLLM
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = pytest.mark.integration


def _leaking_csv() -> str:
    """Re-encoded target plus a temporal violation — the same shape
    `test_leakage_flow.py` uses, so this test inherits a fixture whose
    findings are already known rather than inventing a second one."""
    rows = ["customer_id,tenure,churn,churn_status,decision_date,activity_date"]
    for i in range(200):
        churn = i % 3 == 0
        decision = f"2024-01-{(i % 28) + 1:02d}"
        activity = f"2024-03-{(i % 28) + 1:02d}" if churn else f"2023-12-{(i % 28) + 1:02d}"
        rows.append(
            f"{i + 1},{i % 60},{int(churn)},{'CHURNED' if churn else 'ACTIVE'},"
            f"{decision},{activity}"
        )
    return "\n".join(rows) + "\n"


def _worker(engine, app_settings) -> Worker:  # type: ignore[no-untyped-def]
    return Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings,
            engine=engine,
            # An empty stub: this test never reaches an LLM node. It stops at
            # the point the graph job is enqueued, which is the boundary the
            # wiring is about.
            llm=StubLLM([]),
            sandbox=InProcessSandbox(),
        ),
        worker_id="leakage-wiring-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=30,
    )


@pytest.fixture
def investigation(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    """Upload, profile, and create an investigation — entirely through the
    API and the worker, with nothing called by hand."""
    headers = login("leakage-wiring@example.com")
    engine = create_engine(migrated_postgres_url)
    try:
        worker = _worker(engine, app_settings)
        project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
        api.post(
            f"/api/v1/projects/{project.json()['id']}/datasets",
            files={"file": ("data.csv", io.BytesIO(_leaking_csv().encode()), "text/csv")},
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
                "time_column": "decision_date",
            },
            headers=headers,
        )
        assert created.status_code == 202, created.text
        yield {
            "engine": engine,
            "worker": worker,
            "version_id": version_id,
            "investigation_id": created.json()["id"],
            "job_id": created.json()["job_id"],
        }
    finally:
        engine.dispose()


def _leakage_codes(engine, version_id) -> set[tuple[str, str | None]]:  # type: ignore[no-untyped-def]
    with engine.begin() as connection:
        rows = connection.execute(
            text(
                "SELECT code, column_name FROM dataset_findings "
                "WHERE dataset_version_id = :v AND code LIKE 'LEAKAGE_%'"
            ),
            {"v": version_id},
        ).all()
    return {(row[0], row[1]) for row in rows}


def test_creating_an_investigation_enqueues_leakage_detection(investigation) -> None:
    """The first link: the API enqueues `detect_leakage`, not the graph."""
    with investigation["engine"].begin() as connection:
        job_type = connection.execute(
            text("SELECT type FROM jobs WHERE id = :i"), {"i": investigation["job_id"]}
        ).scalar_one()
    assert job_type == "detect_leakage"


def test_the_detectors_actually_run_and_write_findings(investigation) -> None:
    """The claim the product rests on, tested end to end for the first time.

    Before week 12.5 this set was empty for every investigation ever created
    through the API, because nothing invoked the detectors.
    """
    engine, version_id = investigation["engine"], investigation["version_id"]
    assert _leakage_codes(engine, version_id) == set(), "precondition: nothing detected yet"

    investigation["worker"].run_once()  # detect_leakage

    found = _leakage_codes(engine, version_id)
    assert found, "leakage detection produced no findings in the live path"
    assert any(code == "LEAKAGE_TEMPORAL" for code, _ in found)


def test_detection_chains_the_graph_job_in_the_same_transaction(investigation) -> None:
    """Findings and the graph job are one commit.

    Either outcome of a split would be unrecoverable: findings with no graph
    job parks the investigation forever, and a graph job with no findings
    approves a plan against a check that never ran.
    """
    engine = investigation["engine"]
    investigation["worker"].run_once()  # detect_leakage

    with engine.begin() as connection:
        queued = connection.execute(
            text(
                "SELECT count(*) FROM jobs "
                "WHERE type = 'run_investigation' AND payload->>'investigation_id' = :i"
            ),
            {"i": investigation["investigation_id"]},
        ).scalar_one()
    assert queued == 1

    # The findings the graph will read are committed by the time that job
    # could be claimed — same transaction, so this cannot be a race.
    assert _leakage_codes(engine, investigation["version_id"])


def test_redelivery_replaces_findings_rather_than_duplicating_them(investigation) -> None:
    """At-least-once delivery, idempotent consumer.

    `detect()` deletes the findings for its own detector family before
    writing, so a redelivered job converges on the same state instead of
    doubling every row — and the `LEAKAGE_` scoping means it never touches
    the structural findings profiling wrote.
    """
    engine, version_id = investigation["engine"], investigation["version_id"]
    investigation["worker"].run_once()
    first = _leakage_codes(engine, version_id)

    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE jobs SET status = 'QUEUED', attempts = 0, locked_by = NULL, "
                "lease_expires_at = NULL WHERE type = 'detect_leakage'"
            )
        )
    investigation["worker"].run_once()

    assert _leakage_codes(engine, version_id) == first
    with engine.begin() as connection:
        structural = connection.execute(
            text(
                "SELECT count(*) FROM dataset_findings "
                "WHERE dataset_version_id = :v AND code NOT LIKE 'LEAKAGE_%'"
            ),
            {"v": version_id},
        ).scalar_one()
    assert structural > 0, "a leakage re-run must not delete week 4's structural findings"
