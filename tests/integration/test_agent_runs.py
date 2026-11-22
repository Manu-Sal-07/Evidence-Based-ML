"""`agent_runs` and `GET /investigations/{id}/runs`, through the real worker.

`01 roadmap.md` 14.1/14.4. The graph is driven by the real job registry —
the same wiring the production worker builds — because week 12.5's lesson
was that a component proven in isolation proves nothing about who calls it.
A metering wrapper that works in a unit test and is never installed on the
worker's LLM would be exactly that gap again.
"""

from __future__ import annotations

import io
import json
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

from app.api.main import create_app
from app.config import ModelPriceSetting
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
_REVISION = json.dumps(
    {
        "plans": [
            {
                **_COMMON,
                "feature_columns": ["tenure"],
                "model": {"model_key": "logistic_regression"},
                "is_baseline": False,
                "rationale": "Dropped charges as requested.",
            }
        ]
    }
)


def _investigate(api: TestClient, login, app_settings, url: str, responses: list[str]):  # type: ignore[no-untyped-def]
    """Upload, profile and run the graph to the approval pause (or to a
    failure), exactly as the production worker would."""
    headers = login("metered@example.com")
    engine = create_engine(url)
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings,
            engine=engine,
            llm=StubLLM(responses),
            sandbox=InProcessSandbox(),
        ),
        worker_id="metering-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=30,
    )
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
            "user_request": "what drives churn?",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    ).json()
    worker.run_once()  # detect_leakage -> chains run_investigation
    worker.run_once()  # run_investigation
    return headers, UUID(created["id"]), worker, engine


def _rows(url: str, investigation_id: UUID) -> list[dict[str, Any]]:
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            result = connection.execute(
                text(
                    "SELECT node, kind, status, error, model, llm_calls, prompt_tokens, "
                    "completion_tokens, duration_ms, correlation_id FROM agent_runs "
                    "WHERE investigation_id = :id ORDER BY started_at, id"
                ),
                {"id": investigation_id},
            )
            return [dict(row._mapping) for row in result]
    finally:
        engine.dispose()


def test_every_node_up_to_the_pause_is_recorded_with_its_kind(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    _headers, investigation_id, _worker, engine = _investigate(
        api, login, app_settings, migrated_postgres_url, [_PLANS]
    )
    engine.dispose()
    rows = _rows(migrated_postgres_url, investigation_id)

    assert [(r["node"], r["kind"]) for r in rows] == [
        ("understand_problem", "DETERMINISTIC"),
        ("investigate_dataset", "DETERMINISTIC"),
        ("generate_plans", "LLM"),
        ("await_approval", "DETERMINISTIC"),
    ]
    plans = rows[2]
    # The stub reports 100 prompt + 200 completion tokens per call, as "stub".
    assert (plans["llm_calls"], plans["prompt_tokens"], plans["completion_tokens"]) == (
        1,
        100,
        200,
    )
    assert plans["model"] == "stub"
    assert all(r["status"] == "OK" for r in rows)
    # The worker binds a correlation id per job; the row carries it so a
    # cost line and the job's log lines are one lookup apart.
    assert all(r["correlation_id"] for r in rows)


def test_a_plan_set_rejected_twice_still_records_both_paid_attempts(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    """The gap this week closes. `PlannerRejectedError` carries no usage, so
    before metering moved to the port these 600 tokens were simply lost —
    and "the model burned tokens and still produced garbage" is the case
    anyone reading a cost panel most needs to see."""
    _headers, investigation_id, _worker, engine = _investigate(
        api, login, app_settings, migrated_postgres_url, ["garbage", "still garbage"]
    )
    engine.dispose()
    rows = _rows(migrated_postgres_url, investigation_id)
    [plans] = [r for r in rows if r["node"] == "generate_plans"]

    assert plans["status"] == "FAILED"
    assert plans["error"] == "PLANNER_REJECTED"
    assert plans["llm_calls"] == 2
    assert plans["prompt_tokens"] + plans["completion_tokens"] == 600


def test_a_human_revision_is_metered_as_its_own_step(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    """Not a graph node, but a real model call — attributable to the
    investigation, and named apart from the Skeptic's automatic revision."""
    headers, investigation_id, worker, engine = _investigate(
        api, login, app_settings, migrated_postgres_url, [_PLANS, _REVISION]
    )
    try:
        plans = api.get(f"/api/v1/investigations/{investigation_id}/plans", headers=headers).json()
        candidate = next(p["id"] for p in plans if not p["spec"]["is_baseline"])
        response = api.post(
            f"/api/v1/plans/{candidate}/revise",
            json={"requested_change": "drop charges", "reason": "noisy"},
            headers=headers,
        )
        assert response.status_code == 202, response.text
        worker.run_once()  # revise_plan
    finally:
        engine.dispose()

    rows = _rows(migrated_postgres_url, investigation_id)
    [revision] = [r for r in rows if r["node"] == "human_revision"]
    assert revision["kind"] == "LLM"
    assert revision["status"] == "OK"
    assert revision["prompt_tokens"] == 100


def test_the_database_refuses_a_deterministic_step_that_spent_tokens(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    """`hld.md`'s node labels, enforced where they cannot be bypassed: a node
    declared DETERMINISTIC that reached a model cannot record the fact."""
    _headers, investigation_id, _worker, engine = _investigate(
        api, login, app_settings, migrated_postgres_url, [_PLANS]
    )
    try:
        with (
            pytest.raises(IntegrityError, match="deterministic_has_no_tokens"),
            engine.begin() as connection,
        ):
            connection.execute(
                text(
                    "INSERT INTO agent_runs (id, investigation_id, node, kind, llm_calls, "
                    "prompt_tokens, completion_tokens, duration_ms, status, started_at) "
                    "VALUES (gen_random_uuid(), :id, 'investigate_dataset', "
                    "'DETERMINISTIC', 1, 50, 50, 1, 'OK', now())"
                ),
                {"id": investigation_id},
            )
    finally:
        engine.dispose()


def test_the_endpoint_reports_steps_and_an_unknown_total_when_unpriced(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    headers, investigation_id, _worker, engine = _investigate(
        api, login, app_settings, migrated_postgres_url, [_PLANS]
    )
    engine.dispose()

    body = api.get(f"/api/v1/investigations/{investigation_id}/runs", headers=headers).json()

    assert [run["node"] for run in body["runs"]][:3] == [
        "understand_problem",
        "investigate_dataset",
        "generate_plans",
    ]
    by_node = {run["node"]: run for run in body["runs"]}
    # A step that spent nothing cost exactly nothing — a fact.
    assert by_node["investigate_dataset"]["estimated_cost_usd"] == "0.000000"
    # A step that spent tokens on an unpriced model has an unknown cost —
    # never "0", which would claim the call was free.
    assert by_node["generate_plans"]["estimated_cost_usd"] is None
    assert body["totals"]["estimated_cost_usd"] is None
    assert body["totals"]["unpriced_models"] == ["stub"]
    assert body["totals"]["prompt_tokens"] == 100


def test_a_configured_rate_turns_tokens_into_money_at_read_time(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    """Store tokens, not money: the same rows, priced by a different
    configuration, give a different answer — no row was rewritten."""
    headers, investigation_id, _worker, engine = _investigate(
        api, login, app_settings, migrated_postgres_url, [_PLANS]
    )
    engine.dispose()

    priced = app_settings.model_copy(
        update={
            "llm_prices": {
                "stub": ModelPriceSetting(
                    prompt_per_million=Decimal("1.00"), completion_per_million=Decimal("2.00")
                )
            }
        }
    )
    with TestClient(create_app(priced), base_url="https://testserver") as client:
        body = client.get(f"/api/v1/investigations/{investigation_id}/runs", headers=headers).json()

    # 100 * $1/M + 200 * $2/M = $0.0005
    assert body["totals"]["estimated_cost_usd"] == "0.000500"
    assert body["totals"]["unpriced_models"] == []
