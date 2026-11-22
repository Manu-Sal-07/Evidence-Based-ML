"""The graph, the checkpointer, and the pause — against real Postgres.

`hld.md` §4.4 calls `AWAIT_APPROVAL` the hardest part of V1 because the worker
finishes and exits. The test that decides whether week 7 worked is therefore
not "does the graph run" — it is
`test_a_separate_operating_system_process_can_resume_the_run`, which starts a
run here, tears everything down, and resumes from a **subprocess** that shares
nothing with this one but the database.

Everything else in this file supports that claim or guards a way of faking it.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.agents.composition import investigation_runner
from app.application.profiling import ProfilingService
from app.config import Settings
from app.domain.errors import ConflictError, NotFoundError
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox

pytestmark = pytest.mark.integration

_REPO_ROOT = Path(__file__).parents[2]

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)


def _plans_json(features: list[str]) -> str:
    common = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": features,
        "validation": {"strategy": "stratified_kfold", "n_splits": 5},
        "metrics": ["pr_auc", "roc_auc"],
        "primary_metric": "pr_auc",
    }
    return json.dumps(
        {
            "plans": [
                {**common, "model": {"model_key": "majority_class_baseline"}, "is_baseline": True},
                {**common, "model": {"model_key": "logistic_regression"}},
            ]
        }
    )


@pytest.fixture
def investigation(api: TestClient, login, migrated_postgres_url: str, app_settings):
    """A profiled dataset with an open investigation."""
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
            "user_request": "what drives churn?",
            "task_type": "binary_classification",
            "target": "churn",
        },
        headers=headers,
    )
    # 202, not 201: creating an investigation enqueues the graph run that
    # produces the plans, and that run happens in the worker.
    assert created.status_code == 202, created.text
    return headers, created.json()


def _runner(app_settings: Settings, responses: list[str]):
    engine = create_engine(app_settings.database_url)
    return investigation_runner(
        settings=app_settings,
        engine=engine,
        llm=StubLLM(responses),
        # The in-process sandbox, named explicitly. These tests are about the
        # graph, the checkpointer and the pause; the isolation properties are
        # tested where they are the subject (`test_sandbox.py`), and a real
        # container per test here would add a container start to every one of
        # them to assert nothing they are about.
        sandbox=InProcessSandbox(),
        # Alembic owns this DDL in production; the test database is built by
        # the migration too, so setup() is not needed — passing False here is
        # itself the assertion that the migration created what the library
        # expects.
        run_checkpointer_setup=False,
    )


# --- the pause ----------------------------------------------------------------


def test_the_graph_runs_to_the_interrupt_and_stops(investigation, app_settings) -> None:
    """`invoke()` returns at the boundary. It does not block, and it does not
    run `execute_plan`."""
    _headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        outcome = runner.start(UUID(created["id"]))

    assert outcome.paused_for_approval is True
    assert not outcome.failed
    assert outcome.state.current_node == "await_approval"
    assert len(outcome.state.plan_version_ids) == 2


def test_the_pause_writes_a_checkpoint_to_postgres(
    investigation, app_settings, migrated_postgres_url: str
) -> None:
    """The pause is rows, not a sleeping process."""
    _headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        checkpoints = connection.execute(
            text("SELECT count(*) FROM checkpoints WHERE thread_id = :t"),
            {"t": created["id"]},
        ).scalar_one()
    engine.dispose()
    assert checkpoints > 0


def test_the_investigation_is_marked_awaiting_approval(
    investigation, api: TestClient, app_settings
) -> None:
    headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))

    response = api.get(f"/api/v1/investigations/{created['id']}", headers=headers)
    assert response.json()["status"] == "AWAITING_APPROVAL"


def test_plans_proposed_by_the_graph_are_visible_for_approval(
    investigation, api: TestClient, app_settings
) -> None:
    headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))

    plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
    assert len(plans) == 2
    assert {p["created_by"] for p in plans} == {"planner_agent"}
    assert {p["status"] for p in plans} == {"PROPOSED"}


# --- the resume, and the test that decides the week ---------------------------


def test_a_separate_operating_system_process_can_resume_the_run(
    investigation, api: TestClient, app_settings, migrated_postgres_url: str
) -> None:
    """**The test week 7 exists to pass.**

    Start the graph here, approve over HTTP, then resume from a real
    subprocess: a different interpreter, a different memory space, no shared
    graph object, no shared connection. If this passes, the checkpoint is
    genuinely durable and `hld.md` §4.4's claim holds. Anything done in-process
    would only prove in-memory continuation.
    """
    headers, created = investigation
    investigation_id = created["id"]

    # --- process 1: run to the pause, then let everything go -----------------
    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        assert runner.start(UUID(investigation_id)).paused_for_approval

    plans = api.get(f"/api/v1/investigations/{investigation_id}/plans", headers=headers).json()
    approved = api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers)
    assert approved.status_code == 202, approved.text

    # --- process 2: a genuinely separate OS process --------------------------
    environment = {
        **os.environ,
        "DATABASE_URL": migrated_postgres_url,
        "JWT_SECRET": app_settings.jwt_secret,
        "S3_ACCESS_KEY": app_settings.s3_access_key,
        "S3_SECRET_KEY": app_settings.s3_secret_key,
        "S3_ENDPOINT_URL": app_settings.s3_endpoint_url or "",
        # Week 9: the resumed graph now downloads the dataset to hand it to
        # the sandbox, so the subprocess needs the test bucket rather than the
        # default. Before the executor existed, resume touched no object
        # storage at all and this was not needed.
        "S3_BUCKET": app_settings.s3_bucket,
        "REDIS_URL": app_settings.redis_url,
        "LOG_FORMAT": "console",
    }
    completed = subprocess.run(  # noqa: S603 - fixed argv, no shell, test-only
        [sys.executable, "scripts/resume_investigation.py", investigation_id],
        cwd=_REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )

    result = json.loads(completed.stdout)
    # This fixture's CSV (`churn = i % 2`, unrelated to `tenure`/`charges`)
    # has no real signal — `test_skeptic_flow.py` establishes the same fact
    # in detail — so the candidate's edge over the baseline is noise, the
    # significance test correctly says so, and the verdict is UNSUPPORTED.
    # `_route_after_skeptic` then does exactly what it should with budget
    # still available: it sends the graph to `revise_plan`. `revise_plan`
    # genuinely needs a model — unlike `skeptic`'s and `decide`'s
    # best-effort narration, there is no deterministic fallback for
    # "propose a different plan" — and this subprocess's worker context has
    # no LLM configured beyond the empty default, so the node correctly
    # records a *retryable* `LLM_UNAVAILABLE` failure rather than either
    # inventing a revision or silently completing.
    #
    # `current_node` therefore stays `"skeptic"`: `_fail` records an error
    # without touching `current_node`, so it still names the last node that
    # actually finished, not the one that failed. The script's exit code
    # reflects the failure — this is `outcome.failed`, correctly reported,
    # not a broken resume.
    assert completed.returncode == 1, f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    assert result["resumed_to"] == "skeptic"
    assert result["approved_plan_version_id"] == plans[0]["id"]
    assert result["execution_id"] is not None
    assert result["skeptic_verdict"] == "UNSUPPORTED"
    assert "LLM_UNAVAILABLE" in result["errors"]
    # The whole point of the subprocess: a process that shares nothing with
    # this test but the database trained models and derived citable evidence
    # from them, before the graph ran out of budget-eligible work to do
    # without a model.
    assert result["evidence_count"] > 0


def test_resuming_records_that_execution_started(
    investigation, api: TestClient, app_settings, migrated_postgres_url: str
) -> None:
    """Resume has to arrive somewhere observable, or "it resumed" is not a
    claim any test can make."""
    headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))
    plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
    api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers)

    with _runner(app_settings, []) as runner:
        outcome = runner.resume(UUID(created["id"]))

    # This fixture's CSV has no real feature/target relationship
    # (`test_skeptic_flow.py` establishes the same fact in detail), so the
    # verdict is UNSUPPORTED and `_route_after_skeptic` sends the graph to
    # `revise_plan` — which genuinely needs a model, unlike `skeptic`'s and
    # `decide`'s best-effort narration, and this resume's runner has an
    # *empty* StubLLM (`_runner(app_settings, [])`). `revise_plan` correctly
    # records a retryable `LLM_UNAVAILABLE` failure rather than inventing a
    # revision or silently completing — and `current_node` stays `"skeptic"`
    # because `_fail` records an error without touching it, so it still
    # names the last node that actually finished.
    assert outcome.state.current_node == "skeptic"
    assert outcome.state.evidence_count > 0
    assert outcome.state.skeptic_verdict == "UNSUPPORTED"
    assert outcome.failed
    assert "LLM_UNAVAILABLE" in outcome.error_codes

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        row = connection.execute(
            text(
                "SELECT status, started_at, finished_at FROM executions WHERE investigation_id = :i"
            ),
            {"i": created["id"]},
        ).one()
    engine.dispose()
    # Week 7 asserted RUNNING here, because `execute_plan` did nothing but
    # record the transition. Week 9 put the executor underneath it without
    # moving the interrupt boundary, so the node now runs the experiments and
    # closes the execution out. `started_at` is still the thing that proves
    # the resume arrived; `finished_at` is the new half.
    assert row.status == "COMPLETED"
    assert row.started_at is not None
    assert row.finished_at is not None


def test_resuming_twice_does_not_rewrite_when_execution_started(
    investigation, api: TestClient, app_settings, migrated_postgres_url: str
) -> None:
    """ADR-006: resume must be idempotent, because a redelivered job re-enters
    a node that may have partially completed.

    Week 8's queue guarantees at-least-once delivery, so this is not a
    hypothetical. `started_at` uses `coalesce`, so the second arrival records
    nothing new rather than moving the clock.
    """
    headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))
    plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
    api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers)

    engine = create_engine(migrated_postgres_url)
    with _runner(app_settings, []) as runner:
        runner.resume(UUID(created["id"]))
    with engine.begin() as connection:
        first = connection.execute(
            text("SELECT started_at FROM executions WHERE investigation_id = :i"),
            {"i": created["id"]},
        ).scalar_one()

    # A second resume of a completed graph is refused outright — which is
    # itself the idempotency guarantee, one layer earlier.
    with _runner(app_settings, []) as runner, pytest.raises(ConflictError):
        runner.resume(UUID(created["id"]))

    with engine.begin() as connection:
        second = connection.execute(
            text("SELECT started_at FROM executions WHERE investigation_id = :i"),
            {"i": created["id"]},
        ).scalar_one()
    engine.dispose()
    assert first == second


def test_resuming_without_an_approval_is_refused(investigation, app_settings) -> None:
    """The interrupt is a *gate*, not a speed bump. Resuming a run nobody
    approved would make the human-in-the-loop step optional."""
    _headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))

    with _runner(app_settings, []) as runner, pytest.raises(Exception, match="no plan version"):
        runner.resume(UUID(created["id"]))


def test_resuming_an_investigation_with_no_checkpoint_is_refused(app_settings) -> None:
    with _runner(app_settings, []) as runner, pytest.raises(NotFoundError):
        runner.resume(uuid4())


# --- approval creates the execution in the approval transaction ---------------


def test_approval_creates_exactly_one_execution(
    investigation, api: TestClient, app_settings, migrated_postgres_url: str
) -> None:
    """`hld.md` §4.4: approve the plan and insert the execution in ONE
    transaction, so an approval can never commit with nothing to resume into.
    """
    headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))
    plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
    api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers)

    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        rows = (
            connection.execute(
                text("SELECT idempotency_key FROM executions WHERE investigation_id = :i"),
                {"i": created["id"]},
            )
            .scalars()
            .all()
        )
    engine.dispose()

    assert rows == [f"execute:{plans[0]['id']}"]


def test_the_execution_idempotency_key_is_unique(
    investigation, api: TestClient, app_settings, migrated_postgres_url: str
) -> None:
    """Week 8 redelivers jobs. This index is what makes that harmless."""
    headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))
    plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()
    api.post(f"/api/v1/plans/{plans[0]['id']}/approve", headers=headers)

    engine = create_engine(migrated_postgres_url)
    from sqlalchemy.exc import IntegrityError

    with pytest.raises(IntegrityError, match="executions_idempotency_uq"), engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO executions (id, investigation_id, plan_version_id, project_id, "
                "idempotency_key) VALUES (:id, :inv, :pv, :proj, :key)"
            ),
            {
                "id": uuid4(),
                "inv": created["id"],
                "pv": plans[0]["id"],
                "proj": created["project_id"],
                "key": f"execute:{plans[0]['id']}",
            },
        )
    engine.dispose()


# --- failure handling ----------------------------------------------------------


def test_a_provider_outage_parks_the_investigation_in_needs_llm(
    investigation, api: TestClient, app_settings
) -> None:
    """ADR-010's degraded mode. The distinction between "the provider is down"
    and "the model answered badly" is what lets the first resume cleanly."""
    from app.domain.llm import LLMUnavailableError

    headers, created = investigation
    engine = create_engine(app_settings.database_url)
    with investigation_runner(
        settings=app_settings,
        engine=engine,
        llm=StubLLM([LLMUnavailableError("provider down")]),
    ) as runner:
        outcome = runner.start(UUID(created["id"]))

    assert outcome.failed
    assert "LLM_UNAVAILABLE" in outcome.error_codes
    assert (
        api.get(f"/api/v1/investigations/{created['id']}", headers=headers).json()["status"]
        == "NEEDS_LLM"
    )


def test_a_rejected_plan_set_fails_the_investigation(
    investigation, api: TestClient, app_settings
) -> None:
    """A model that answered badly twice is not retryable — retrying costs
    money to get the same answer."""
    headers, created = investigation

    with _runner(app_settings, ["garbage", "still garbage"]) as runner:
        outcome = runner.start(UUID(created["id"]))

    assert outcome.failed
    assert (
        api.get(f"/api/v1/investigations/{created['id']}", headers=headers).json()["status"]
        == "FAILED"
    )


def test_a_failing_node_stops_the_graph_rather_than_carrying_the_error_forward(
    investigation, app_settings
) -> None:
    """Without the conditional edges, a failure would produce a second,
    confusing failure in a node that never had valid inputs — and the
    checkpoint would name the wrong culprit."""
    _headers, created = investigation

    with _runner(app_settings, ["not json", "still not json"]) as runner:
        outcome = runner.start(UUID(created["id"]))

    # Exactly one error, from the node that actually failed.
    assert len(outcome.state.errors) == 1
    assert outcome.state.errors[0].node == "generate_plans"


# --- the checkpointer schema ---------------------------------------------------


def test_checkpointer_schema_has_not_drifted(app_settings) -> None:
    """Alembic owns LangGraph's tables, so a library upgrade must fail here.

    Migration `d3a71b8c05f2` copies `PostgresSaver.MIGRATIONS`. If an upgrade
    adds a step, the copy is stale and the production schema would be wrong —
    so the count is asserted against the installed library rather than trusted.
    """
    from langgraph.checkpoint.postgres import PostgresSaver

    from app.infrastructure.db.migrations.versions.d3a71b8c05f2_checkpointer_tables_and_executions import (  # noqa: E501
        CHECKPOINTER_SCHEMA_VERSION,
    )

    assert len(PostgresSaver.MIGRATIONS) == CHECKPOINTER_SCHEMA_VERSION, (
        "LangGraph's checkpointer schema changed. Write an Alembic migration for the "
        "new steps and update CHECKPOINTER_SCHEMA_VERSION."
    )


def test_the_graph_works_against_the_alembic_created_tables(investigation, app_settings) -> None:
    """`run_checkpointer_setup=False` everywhere above is the real assertion:
    if the migration had not created the right tables, every test in this file
    would have failed on the first checkpoint write."""
    _headers, created = investigation

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        state = runner.snapshot(UUID(created["id"]))
        assert state is None  # nothing run yet

        runner.start(UUID(created["id"]))
        state = runner.snapshot(UUID(created["id"]))

    assert state is not None
    assert state.investigation_id == UUID(created["id"])


def test_an_execution_cannot_claim_a_project_its_investigation_does_not_belong_to(
    investigation, api: TestClient, app_settings, migrated_postgres_url: str
) -> None:
    """The composite foreign key, and the IDOR it prevents.

    `executions.project_id` is a denormalised authz shortcut, which makes it a
    second source of truth. Left unconstrained, one bad INSERT — an
    investigation from project A paired with project B's id — would hand
    project B's owner access to project A's run, because every authorization
    query trusts the shortcut. The optimisation would have created the
    vulnerability.

    `executions_investigation_project_fk` points at
    `investigations (id, project_id)`, so the mismatch is unrepresentable
    rather than merely unlikely. Found in the week-7 learning loop; the table
    originally shipped with two independent foreign keys and nothing tying
    them together.
    """
    from sqlalchemy.exc import IntegrityError

    headers, created = investigation

    # A second project, owned by the same user — the mismatch does not even
    # need a second tenant to be dangerous, only a wrong id.
    other = api.post("/api/v1/projects", json={"name": "other"}, headers=headers)
    assert other.status_code == 201, other.text
    foreign_project_id = other.json()["id"]
    assert foreign_project_id != created["project_id"]

    with _runner(app_settings, [_plans_json(["tenure", "charges"])]) as runner:
        runner.start(UUID(created["id"]))
    plans = api.get(f"/api/v1/investigations/{created['id']}/plans", headers=headers).json()

    engine = create_engine(migrated_postgres_url)
    with (
        pytest.raises(IntegrityError, match="executions_investigation_project_fk"),
        engine.begin() as c,
    ):
        c.execute(
            text(
                "INSERT INTO executions (id, investigation_id, plan_version_id, project_id, "
                "idempotency_key) VALUES (:id, :inv, :pv, :proj, :key)"
            ),
            {
                "id": uuid4(),
                "inv": created["id"],
                "pv": plans[0]["id"],
                # The lie: this investigation does not belong to this project.
                "proj": foreign_project_id,
                "key": f"mismatch:{uuid4()}",
            },
        )
    engine.dispose()
