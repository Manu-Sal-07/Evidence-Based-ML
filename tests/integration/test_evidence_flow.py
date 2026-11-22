"""What collection writes, and what it refuses to write twice.

Built on top of week 9's fixtures rather than beside them: the execution these
tests collect from is produced by uploading a CSV, profiling it, running the
graph to the interrupt, approving a plan and training in a sandbox. Inserting
`metrics` rows by hand would test the derivation against data of our own
invention, and the derivation already has a unit suite for that. What is only
testable here is the **join** — that the numbers the executor stored are the
numbers the evidence cites, and that the provenance columns point at rows that
actually exist.
"""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.application.evidence import EvidenceService
from app.application.execution import ExecutionService
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyEvidenceRepository,
    SqlAlchemyExecutionRepository,
    SqlAlchemyExperimentRepository,
    SqlAlchemyInvestigationRepository,
    SqlAlchemyPlanRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyProjectRepository,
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

# The planner's prose, carried verbatim into a claim. Written here so the test
# can assert the claim text was *not* paraphrased on the way through.
RATIONALE = "Logistic regression should beat the majority-class floor on pr_auc."


def _plans_json() -> str:
    common = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": ["tenure", "charges"],
        "validation": {"strategy": "stratified_kfold", "n_splits": 5},
        "metrics": ["pr_auc", "roc_auc"],
        "primary_metric": "pr_auc",
    }
    return json.dumps(
        {
            "plans": [
                {
                    **common,
                    "model": {"model_key": "majority_class_baseline"},
                    "is_baseline": True,
                    "rationale": "An honest floor to measure against.",
                },
                {
                    **common,
                    "model": {"model_key": "logistic_regression"},
                    "rationale": RATIONALE,
                },
            ]
        }
    )


@pytest.fixture
def engine(migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    eng = create_engine(migrated_postgres_url)
    yield eng
    eng.dispose()


@pytest.fixture
def executed(api: TestClient, login, engine, app_settings):  # type: ignore[no-untyped-def]
    """An investigation trained all the way through, ready to be collected."""
    headers = login()
    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings,
            engine=engine,
            llm=StubLLM([_plans_json()]),
            sandbox=InProcessSandbox(),
        ),
        worker_id="evidence-fixture-worker",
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
    candidate = next(p["id"] for p in plans if not p["spec"]["is_baseline"])
    approved = api.post(f"/api/v1/plans/{candidate}/approve", headers=headers)
    assert approved.status_code == 202, approved.text

    with engine.begin() as connection:
        execution_id = connection.execute(
            text("SELECT id FROM executions WHERE investigation_id = :i"),
            {"i": investigation_id},
        ).scalar_one()

    _execute(engine, app_settings, execution_id)
    return {
        "headers": headers,
        "investigation_id": investigation_id,
        "execution_id": execution_id,
        "dataset_version_id": version_id,
    }


def _execute(engine, app_settings, execution_id):  # type: ignore[no-untyped-def]
    with Session(engine, expire_on_commit=False) as session:
        ExecutionService(
            executions=SqlAlchemyExecutionRepository(session),
            experiments=SqlAlchemyExperimentRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            datasets=SqlAlchemyDatasetRepository(session),
            object_store=S3ObjectStore(app_settings),
            sandbox=InProcessSandbox(),
            sandbox_image=IMAGE,
            uow=SqlAlchemyUnitOfWork(session),
        ).execute(execution_id)


def _collect(engine, execution_id):  # type: ignore[no-untyped-def]
    """Build the service, collect, and **close the session**.

    The `with` matters for the reason week 9 recorded: a leaked session leaves
    a connection idle in a transaction, and `clean_tables`' `TRUNCATE` then
    blocks forever — a suite that hangs rather than fails.
    """
    with Session(engine, expire_on_commit=False) as session:
        service = EvidenceService(
            evidence=SqlAlchemyEvidenceRepository(session),
            executions=SqlAlchemyExecutionRepository(session),
            experiments=SqlAlchemyExperimentRepository(session),
            investigations=SqlAlchemyInvestigationRepository(session),
            plans=SqlAlchemyPlanRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            projects=SqlAlchemyProjectRepository(session),
            uow=SqlAlchemyUnitOfWork(session),
        )
        return service.collect(execution_id)


# --- what gets written --------------------------------------------------------


def test_collection_derives_a_row_for_each_experiment_and_one_comparison(executed, engine) -> None:
    collected = _collect(engine, executed["execution_id"])

    kinds = sorted(row.kind for row in collected.evidence)
    assert kinds.count("MODEL_PERFORMANCE") == 2  # the baseline and the candidate
    assert kinds.count("MODEL_COMPARISON") == 1
    assert kinds.count("DATASET_PROFILE") == 1
    assert not collected.was_replayed


def test_every_derived_number_can_name_what_produced_it(executed, engine) -> None:
    """CONTEXT.md §32, checked against rows rather than against a docstring.

    The provenance columns are foreign keys, so this assertion is really two:
    that they are populated, and — because the insert succeeded at all — that
    they point at rows that exist.
    """
    _collect(engine, executed["execution_id"])

    with engine.begin() as connection:
        rows = (
            connection.execute(
                text(
                    "SELECT kind, dataset_version_id, execution_id, experiment_id, "
                    "tool, tool_version FROM evidence ORDER BY kind"
                )
            )
            .mappings()
            .all()
        )

    by_kind = {row["kind"]: row for row in rows}
    comparison = by_kind["MODEL_COMPARISON"]
    assert comparison["execution_id"] is not None
    assert comparison["experiment_id"] is not None
    assert comparison["dataset_version_id"] == executed["dataset_version_id"]
    assert comparison["tool"] == "evidence_deriver"

    # The profile summary was true before this execution ran and stays true
    # after it, so it is *not* stamped with the execution. Week 11 reruns the
    # same investigation against a second execution and must not find this row
    # attributed to a training run it had nothing to do with.
    assert by_kind["DATASET_PROFILE"]["execution_id"] is None
    assert by_kind["DATASET_PROFILE"]["tool"] == "dataset_profiler"


def test_the_comparison_cites_the_metrics_that_are_actually_stored(executed, engine) -> None:
    """The join these tests exist for: derived mean == the mean of the rows."""
    _collect(engine, executed["execution_id"])

    with engine.begin() as connection:
        payload = connection.execute(
            text("SELECT payload FROM evidence WHERE kind = 'MODEL_COMPARISON'")
        ).scalar_one()
        stored_mean = connection.execute(
            text(
                "SELECT avg(m.value) FROM metrics m "
                "JOIN experiment_runs r ON r.id = m.experiment_run_id "
                "JOIN experiments e ON e.id = r.experiment_id "
                "WHERE e.kind = 'CANDIDATE' AND m.name = 'pr_auc'"
            )
        ).scalar_one()

    assert payload["metric"] == "pr_auc"
    assert payload["candidate"]["mean"] == pytest.approx(float(stored_mean))
    # Both experiments ran the same 5 stratified folds with the same seed, so
    # the comparison is paired — the tighter estimate, and the one week 11
    # weighs against `signed_delta_stdev`.
    assert payload["paired"] is True
    assert payload["folds_compared"] == 5


# --- the claim graph ----------------------------------------------------------


def test_the_claim_quotes_the_planner_verbatim(executed, engine) -> None:
    """Not summarised, not rephrased.

    A claim whose wording drifted from the rationale the reviewer read before
    approving would be a different claim wearing an approval it never got.
    """
    collected = _collect(engine, executed["execution_id"])

    assert len(collected.claims) == 1
    claim = collected.claims[0]
    assert claim.text == RATIONALE
    assert claim.created_by == "planner_agent"
    # PROPOSED, and no confidence. Week 11's deterministic policy is the only
    # thing allowed to move either column — an LLM that could write SUPPORTED
    # here would be an LLM enforcing a verdict.
    assert claim.status == "PROPOSED"
    assert claim.confidence is None


def test_the_edge_direction_is_computed_from_the_numbers(executed, engine) -> None:
    """Prose in, arithmetic out.

    Logistic regression genuinely does beat a majority-class floor on this
    data, so the edge is SUPPORTS — and the assertion below ties it to the
    payload rather than to the expectation, so the test still means something
    if the model ever stops winning.
    """
    _collect(engine, executed["execution_id"])

    with engine.begin() as connection:
        row = (
            connection.execute(
                text(
                    "SELECT ce.relation, ce.weight, e.payload "
                    "FROM claim_evidence ce JOIN evidence e ON e.id = ce.evidence_id"
                )
            )
            .mappings()
            .one()
        )

    expected = "SUPPORTS" if row["payload"]["candidate_scored_better"] else "CONTRADICTS"
    assert row["relation"] == expected
    # `weight` is how *strongly* the evidence bears on the claim, which is a
    # judgement from the fold spread — week 11's, not this week's.
    assert row["weight"] is None


# --- idempotency --------------------------------------------------------------


def test_collecting_twice_writes_nothing_the_second_time(executed, engine) -> None:
    """The at-least-once case, which is normal rather than exceptional.

    `collect_evidence` runs in the same graph run as `execute_plan`, so a
    worker that dies between the evidence write and the checkpoint write gets
    this node replayed on redelivery. Without the derivation key the replay
    would double every row, and the Skeptic would weigh one fact twice.
    """
    first = _collect(engine, executed["execution_id"])
    second = _collect(engine, executed["execution_id"])

    assert second.was_replayed
    assert second.evidence == []
    assert second.claims == []

    with engine.begin() as connection:
        counts = (
            connection.execute(
                text(
                    "SELECT (SELECT count(*) FROM evidence) AS evidence, "
                    "(SELECT count(*) FROM claims) AS claims, "
                    "(SELECT count(*) FROM claim_evidence) AS links"
                )
            )
            .mappings()
            .one()
        )

    assert counts["evidence"] == len(first.evidence)
    assert counts["claims"] == 1
    assert counts["links"] == 1


def test_the_database_refuses_a_duplicate_even_without_the_check(executed, engine) -> None:
    """The constraint, not just the lookup.

    Two concurrent deliveries can both pass the "already collected?" check
    before either commits — the check alone is a TOCTOU race. This inserts a
    duplicate key directly, the way a second transaction would, and asserts
    the database is what stops it.
    """
    _collect(engine, executed["execution_id"])

    with engine.begin() as connection:
        existing = (
            connection.execute(text("SELECT * FROM evidence WHERE kind = 'MODEL_COMPARISON'"))
            .mappings()
            .one()
        )

    with pytest.raises(Exception, match="evidence_derivation_key_uq"), engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO evidence (id, investigation_id, project_id, kind, payload, "
                "tool, tool_version, parameters, derivation_key) "
                "VALUES (gen_random_uuid(), :inv, :proj, :kind, '{}'::jsonb, "
                "'evidence_deriver', '1.0.0', '{}'::jsonb, :key)"
            ),
            {
                "inv": existing["investigation_id"],
                "proj": existing["project_id"],
                "kind": existing["kind"],
                "key": existing["derivation_key"],
            },
        )


def test_a_denormalised_project_cannot_disagree_with_the_investigation(executed, engine) -> None:
    """The composite foreign key, which is an authorization control.

    `evidence.project_id` is denormalised so a read can be authorized in one
    indexed lookup. A denormalised owner that can drift is a second source of
    truth — and a second source of truth about *who owns this row* is a
    cross-project IDOR waiting to happen. The FK makes the disagreement
    unrepresentable rather than merely untested.
    """
    _collect(engine, executed["execution_id"])

    with (
        pytest.raises(Exception, match="evidence_investigation_project_fk"),
        engine.begin() as connection,
    ):
        connection.execute(
            text(
                "UPDATE evidence SET project_id = gen_random_uuid() WHERE kind = 'DATASET_PROFILE'"
            )
        )


# --- the read API -------------------------------------------------------------


def test_the_api_returns_the_graph_with_its_provenance(executed, api: TestClient, engine) -> None:
    _collect(engine, executed["execution_id"])
    headers = executed["headers"]
    investigation_id = executed["investigation_id"]

    evidence = api.get(f"/api/v1/investigations/{investigation_id}/evidence", headers=headers)
    claims = api.get(f"/api/v1/investigations/{investigation_id}/claims", headers=headers)

    assert evidence.status_code == 200
    assert claims.status_code == 200
    comparison = next(e for e in evidence.json() if e["kind"] == "MODEL_COMPARISON")
    assert comparison["tool_version"]
    assert comparison["experiment_id"] is not None
    # An internal idempotency key is not an address, and exposing it would
    # make changing how a row is keyed a breaking API change.
    assert "derivation_key" not in comparison

    claim = claims.json()[0]
    assert claim["created_by"] == "planner_agent"
    assert claim["evidence"][0]["evidence_id"] == comparison["id"]


def test_the_evidence_list_can_be_filtered_by_kind(executed, api: TestClient, engine) -> None:
    _collect(engine, executed["execution_id"])

    response = api.get(
        f"/api/v1/investigations/{executed['investigation_id']}/evidence",
        params={"kind": "MODEL_PERFORMANCE"},
        headers=executed["headers"],
    )

    assert response.status_code == 200
    assert {row["kind"] for row in response.json()} == {"MODEL_PERFORMANCE"}


def test_there_is_no_route_that_writes_evidence(api: TestClient, executed) -> None:
    """Evidence is derived, never submitted.

    A client that could POST an evidence row would make the citation layer as
    trustworthy as its least careful caller — and the Skeptic reasons over
    exactly these rows. The absence of the route is the control.
    """
    response = api.post(
        f"/api/v1/investigations/{executed['investigation_id']}/evidence",
        json={"kind": "MODEL_COMPARISON", "payload": {"delta": 0.99}},
        headers=executed["headers"],
    )

    assert response.status_code == 405
