"""What the executor stores, and what it refuses to store twice.

Deliberately uses `InProcessSandbox`: these tests are about experiments,
folds, metrics, exit reasons and idempotency, none of which is a property of a
namespace. The walls get their own tests in
`tests/security/test_sandbox_isolation.py`, against real containers, where
they are the subject.

Splitting them that way is what keeps both honest. If the isolation tests were
folded in here, every persistence assertion would pay a container start; if
these were folded in there, a failure would not say whether the sandbox or the
schema was wrong.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.application.execution import ExecutionService
from app.domain.sandbox import ResultEnvelope, SandboxReport, SandboxRequest
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyExecutionRepository,
    SqlAlchemyExperimentRepository,
    SqlAlchemyInvestigationRepository,
    SqlAlchemyPlanRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("clean_tables")]

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)

IMAGE = "test-sandbox-image:pinned"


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


class FailingSandbox:
    """A sandbox whose container always dies the way we ask.

    Exists so the failure-recording path can be tested at all. An OOM kill is
    not something a test can reliably provoke on demand with a real container
    — the amount of memory scikit-learn needs is not a constant — and the
    thing under test here is what the *service* writes when told a container
    died, not whether the kernel kills it.
    """

    def __init__(self, exit_reason: str = "oom_killed", exit_code: int = 137) -> None:
        self.exit_reason = exit_reason
        self.exit_code = exit_code
        self.calls = 0

    def run(self, request: SandboxRequest, *, dataset_path: Path) -> SandboxReport:
        self.calls += 1
        return SandboxReport(
            exit_reason=self.exit_reason,
            exit_code=self.exit_code,
            duration_seconds=1.5,
            result=None,
        )


class RunnerReportedFailureSandbox:
    """A container that lived, but whose runner reported the request was wrong."""

    def run(self, request: SandboxRequest, *, dataset_path: Path) -> SandboxReport:
        return SandboxReport(
            exit_reason="nonzero_exit",
            exit_code=10,
            duration_seconds=0.4,
            result=ResultEnvelope.model_validate(
                {
                    "ok": False,
                    "error": {"code": "invalid_input", "message": "no such column: nope"},
                }
            ),
        )


@pytest.fixture
def engine(migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    eng = create_engine(migrated_postgres_url)
    yield eng
    eng.dispose()


def _investigation_awaiting_approval(api: TestClient, login, engine, app_settings):  # type: ignore[no-untyped-def]
    """Upload, profile, investigate — stopping at the approval interrupt.

    Built the long way on purpose: an `executions` row inserted by hand would
    not prove that what the executor receives is what approval actually
    produces, which is the join these tests sit on top of.
    """
    headers = login()
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings,
            engine=engine,
            llm=StubLLM([_plans_json(["tenure", "charges"])]),
            sandbox=InProcessSandbox(),
        ),
        worker_id="fixture-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=30,
    )

    project = api.post("/api/v1/projects", json={"name": "p"}, headers=headers)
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
    worker.run_once()  # detect_leakage: writes findings, enqueues the graph (week 12.5)
    worker.run_once()  # run_investigation -> pauses at the interrupt

    investigation_id = created.json()["id"]
    plans = api.get(f"/api/v1/investigations/{investigation_id}/plans", headers=headers).json()
    return {
        "headers": headers,
        "investigation_id": investigation_id,
        "candidate_id": next(p["id"] for p in plans if not p["spec"]["is_baseline"]),
        "baseline_id": next(p["id"] for p in plans if p["spec"]["is_baseline"]),
    }


@pytest.fixture
def approved_execution(api: TestClient, login, engine, app_settings):
    """The common case: the reviewer approved the candidate."""
    setup = _investigation_awaiting_approval(api, login, engine, app_settings)
    approved = api.post(f"/api/v1/plans/{setup['candidate_id']}/approve", headers=setup["headers"])
    assert approved.status_code == 202, approved.text

    with engine.begin() as connection:
        execution_id = connection.execute(
            text("SELECT id FROM executions WHERE investigation_id = :i"),
            {"i": setup["investigation_id"]},
        ).scalar_one()
    return {**setup, "execution_id": execution_id}


def _execute(engine, app_settings, execution_id, sandbox=None):  # type: ignore[no-untyped-def]
    """Build the service, run it, and **close the session**.

    The `with` is not tidiness. The first version of this helper returned a
    service holding a `Session` that nobody closed, so each test leaked a
    connection sitting idle in a transaction — and `clean_tables`' `TRUNCATE`
    then blocked on it forever. The whole file hung rather than failed, which
    is the worst way for a test bug to present: no assertion, no traceback,
    just a suite that never finishes.
    """
    with Session(engine, expire_on_commit=False) as session:
        service = ExecutionService(
            executions=SqlAlchemyExecutionRepository(session),
            experiments=SqlAlchemyExperimentRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            datasets=SqlAlchemyDatasetRepository(session),
            object_store=S3ObjectStore(app_settings),
            sandbox=sandbox or InProcessSandbox(),
            sandbox_image=IMAGE,
            uow=SqlAlchemyUnitOfWork(session),
        )
        return service.execute(execution_id)


# --- what gets stored ---------------------------------------------------------


def test_approving_a_candidate_also_runs_its_baseline(
    approved_execution, engine, app_settings
) -> None:
    """`hld.md` §4.3: "baseline first, then candidates".

    A reviewer who picks the gradient-boosting candidate has not separately
    clicked approve on the majority-class baseline beside it — but executing
    only what was clicked would produce a candidate's ROC AUC with nothing to
    compare it against, which is the "0.94 sounds good" failure this product
    exists to prevent. Approving a candidate is treated as approving its
    comparison floor.
    """
    result = _execute(engine, app_settings, approved_execution["execution_id"])

    assert result.succeeded
    kinds = [e.experiment.kind for e in result.experiments]
    # Baseline first: it is the cheap one, so a resource failure on the
    # expensive candidate still leaves a floor recorded rather than nothing.
    assert kinds == ["BASELINE", "CANDIDATE"]
    assert result.experiments[0].experiment.model_key == "majority_class_baseline"
    assert result.experiments[1].experiment.model_key == "logistic_regression"


def test_approving_a_baseline_runs_only_that(api: TestClient, login, engine, app_settings) -> None:
    """No second model is invented when the approved plan is already the floor.

    The mirror of the test above, and the reason `_plans_to_run` checks
    `is_baseline` rather than always prepending something: a baseline has
    nothing to be compared against, so running a candidate alongside it would
    execute a model nobody approved.

    Built from a fresh investigation rather than by un-approving the one the
    shared fixture made. That was the first attempt, and week 6's
    `forbid_approved_plan_mutation` trigger refused it — correctly. An
    approved plan version is immutable *including from raw SQL*, which is
    exactly the property `test_an_approved_plan_cannot_be_moved_back_to_proposed`
    exists to guarantee. A test that needed that guarantee weakened would be a
    test worth deleting.
    """
    setup = _investigation_awaiting_approval(api, login, engine, app_settings)

    approved = api.post(f"/api/v1/plans/{setup['baseline_id']}/approve", headers=setup["headers"])
    assert approved.status_code == 202, approved.text

    with engine.begin() as connection:
        execution_id = connection.execute(
            text("SELECT id FROM executions WHERE plan_version_id = :p"),
            {"p": setup["baseline_id"]},
        ).scalar_one()

    result = _execute(engine, app_settings, execution_id)
    assert [e.experiment.kind for e in result.experiments] == ["BASELINE"]
    assert result.experiments[0].experiment.model_key == "majority_class_baseline"


def test_every_fold_is_stored_with_its_own_metrics(
    approved_execution, engine, app_settings
) -> None:
    """Per-fold rows, because week 11 judges an improvement against variance.

    A mean computed at write time would already have destroyed the only
    evidence that could support or refute "this 1.5% is real".
    """
    _execute(engine, app_settings, approved_execution["execution_id"])

    with engine.begin() as connection:
        folds = connection.execute(
            text(
                "SELECT e.kind, r.fold_index, r.status FROM experiment_runs r "
                "JOIN experiments e ON e.id = r.experiment_id "
                "ORDER BY e.kind, r.fold_index"
            )
        ).all()
        metrics = connection.execute(
            text("SELECT m.name, count(*) FROM metrics m GROUP BY m.name ORDER BY m.name")
        ).all()

    # 2 experiments x 5 folds.
    assert len(folds) == 10
    assert [f.fold_index for f in folds if f.kind == "CANDIDATE"] == [0, 1, 2, 3, 4]
    assert all(f.status == "COMPLETED" for f in folds)
    # Both plan metrics, once per fold per experiment.
    assert dict(metrics) == {"pr_auc": 10, "roc_auc": 10}


def test_the_reproducibility_record_is_stored_with_every_experiment(
    approved_execution, engine, app_settings
) -> None:
    """ "Same spec + same bytes + same image = same numbers" needs the image.

    Without `sandbox_image` and `executor_version`, a rerun that disagrees
    with a stored result has no explanation: "the data changed", "our code
    changed" and "scikit-learn changed" would all look identical.
    """
    _execute(engine, app_settings, approved_execution["execution_id"])

    with engine.begin() as connection:
        rows = connection.execute(
            text("SELECT sandbox_image, executor_version, validation_spec FROM experiments")
        ).all()

    assert rows
    for row in rows:
        assert row.sandbox_image == IMAGE
        assert row.executor_version == "1.0.0"
        # The split is recorded too, so "what did we actually validate with"
        # survives independently of the plan document it came from.
        assert row.validation_spec["strategy"] == "stratified_kfold"


# --- idempotency --------------------------------------------------------------


def test_a_redelivered_job_does_not_retrain_or_duplicate(
    approved_execution, engine, app_settings
) -> None:
    """At-least-once delivery, made harmless by a lookup and a constraint.

    ADR-004 redelivers jobs, so a second `execute` on the same execution is a
    normal event rather than an anomaly. It must neither spend two minutes
    refitting nor store a second set of metrics differing only by noise.
    """
    first = _execute(engine, app_settings, approved_execution["execution_id"])
    assert first.was_replayed is False

    second = _execute(engine, app_settings, approved_execution["execution_id"])
    assert second.was_replayed is True
    assert second.experiments == []

    with engine.begin() as connection:
        experiments = connection.execute(text("SELECT count(*) FROM experiments")).scalar_one()
        metrics = connection.execute(text("SELECT count(*) FROM metrics")).scalar_one()
    assert experiments == 2
    assert metrics == 20


def test_the_lookup_is_backed_by_a_constraint_not_trusted_alone(
    approved_execution, engine, app_settings
) -> None:
    """A check without a constraint is a TOCTOU race two workers will lose.

    The lookup skips the expensive work; the unique index is what actually
    decides. This goes at the table directly, the way a concurrent worker
    would, and asserts the database refuses.
    """
    from sqlalchemy.exc import IntegrityError

    _execute(engine, app_settings, approved_execution["execution_id"])

    with engine.begin() as connection:
        existing = connection.execute(
            text("SELECT execution_id, plan_version_id FROM experiments LIMIT 1")
        ).one()

    with (
        pytest.raises(IntegrityError, match="experiments_execution_plan_uq"),
        engine.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO experiments (id, execution_id, plan_version_id, kind, model_key, "
                "validation_spec, executor_version, sandbox_image) "
                "VALUES (:id, :e, :p, 'CANDIDATE', 'logistic_regression', '{}'::jsonb, '1', 'x')"
            ),
            {"id": uuid4(), "e": existing.execution_id, "p": existing.plan_version_id},
        )


# --- failure is recorded, not discarded ---------------------------------------


def test_a_killed_container_is_recorded_with_its_exit_reason(
    approved_execution, engine, app_settings
) -> None:
    """ADR-005: "'Failed' with no reason is useless to a user."

    A user told `oom_killed` knows to shrink the model. One told only that it
    failed knows nothing and will ask us. The experiment row survives too —
    deleting it would lose which plan failed and how long it ran first.
    """
    sandbox = FailingSandbox(exit_reason="oom_killed", exit_code=137)
    result = _execute(engine, app_settings, approved_execution["execution_id"], sandbox)

    assert result.succeeded is False
    assert all(e.exit_reason == "oom_killed" for e in result.experiments)

    with engine.begin() as connection:
        runs = connection.execute(text("SELECT status, resource_usage FROM experiment_runs")).all()
        execution = connection.execute(
            text("SELECT status, error_code FROM executions WHERE id = :i"),
            {"i": approved_execution["execution_id"]},
        ).one()

    assert runs and all(r.status == "FAILED" for r in runs)
    assert all(r.resource_usage["exit_reason"] == "oom_killed" for r in runs)
    assert all(r.resource_usage["exit_code"] == 137 for r in runs)
    assert execution.status == "FAILED"
    assert execution.error_code == "experiment_failed"


def test_a_runner_reported_failure_keeps_its_code_for_the_retry_decision(
    approved_execution, engine, app_settings
) -> None:
    """The distinction that drives whether the queue retries.

    A runner that reported `invalid_input` has told us the request is wrong
    and will be wrong next time. A container killed from outside produced no
    result at all and may simply have needed more memory. Collapsing the two
    would either retry the unretryable or give up on the transient.
    """
    result = _execute(
        engine, app_settings, approved_execution["execution_id"], RunnerReportedFailureSandbox()
    )

    assert result.succeeded is False
    with engine.begin() as connection:
        usage = connection.execute(text("SELECT resource_usage FROM experiment_runs")).all()
    assert all(u.resource_usage["error_code"] == "invalid_input" for u in usage)
    assert all("no such column" in u.resource_usage["error_message"] for u in usage)


def test_the_baseline_still_runs_when_the_candidate_is_going_to_fail(
    approved_execution, engine, app_settings
) -> None:
    """Ordering with a purpose: the cheap, safe experiment goes first.

    If the expensive candidate exhausts the memory limit, the run still leaves
    a recorded floor rather than nothing at all — which is strictly more
    useful to the user than an empty execution.
    """
    sandbox = FailingSandbox()
    _execute(engine, app_settings, approved_execution["execution_id"], sandbox)
    # Both were attempted, and the baseline was attempted first.
    assert sandbox.calls == 2

    with engine.begin() as connection:
        kinds = (
            connection.execute(text("SELECT kind FROM experiments ORDER BY created_at, kind"))
            .scalars()
            .all()
        )
    assert kinds[0] == "BASELINE"


# --- the database as the last line --------------------------------------------


@pytest.mark.parametrize("bad_value", ["NaN", "Infinity", "-Infinity"])
def test_a_non_finite_metric_is_refused_by_the_database(
    approved_execution, engine, app_settings, bad_value: str
) -> None:
    """NaN would survive all the way into a Skeptic comparison.

    `nan > threshold` is silently False in every language that implements
    IEEE 754, so a model that produced garbage would read as one that merely
    underperformed — and the Skeptic would report "no significant improvement"
    about a number that is not a number. `compute_metrics` already omits
    metrics it cannot compute; this is the constraint that catches it if that
    ever regresses, because the application is not the only thing that writes
    to this table.
    """
    from sqlalchemy.exc import IntegrityError

    _execute(engine, app_settings, approved_execution["execution_id"])
    with engine.begin() as connection:
        run_id = connection.execute(text("SELECT id FROM experiment_runs LIMIT 1")).scalar_one()

    with (
        pytest.raises(IntegrityError, match="metrics_value_is_finite_check"),
        engine.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO metrics (id, experiment_run_id, name, value) "
                "VALUES (:id, :r, 'injected', CAST(:v AS float8))"
            ),
            {"id": uuid4(), "r": run_id, "v": bad_value},
        )


def test_the_execution_is_closed_out_with_a_finish_time(
    approved_execution, engine, app_settings
) -> None:
    """The lifecycle ends where the work ends.

    `finished_at` uses `coalesce` in the repository, for the same reason
    `started_at` does: a redelivered job re-entering this path must not rewrite
    when the work actually ended.
    """
    before = datetime.now(UTC)
    _execute(engine, app_settings, approved_execution["execution_id"])

    with engine.begin() as connection:
        row = connection.execute(
            text("SELECT status, started_at, finished_at FROM executions WHERE id = :i"),
            {"i": approved_execution["execution_id"]},
        ).one()

    assert row.status == "COMPLETED"
    assert row.finished_at is not None
    assert row.finished_at >= before
