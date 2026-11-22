"""Human-initiated plan revision — week 13's "Engineer Override".

`01 roadmap.md` §4: `CONTEXT.md` §5 and §38 promise a human can redirect a
plan before it runs. Until this week the only verbs on a `PROPOSED` plan
were Approve and Reject; the revision machinery (`plan_versions.status`, the
`SUPERSEDED` transition, `created_by IN ('planner_agent','user')`) already
existed but was reachable only when the Skeptic rejected an *approved,
executed* plan automatically (`test_plan_revision.py`).

Two levels, the same split week 12.5's `test_leakage_wiring.py` uses:

- `test_the_worker_*` goes through the real API and the real job registry,
  because a service method working in isolation proves nothing about who
  calls it in production — that is exactly the gap week 12.5 found.
- Everything else calls `PlanService.apply_human_revision` directly, the way
  `test_plan_revision.py` calls `propose_revision_for_graph` directly, to
  exercise the gates (the baseline restriction, the budget, the leakage
  check) without a Docker container start.
"""

from __future__ import annotations

import io
import json
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.agents.composition import plan_service_factory
from app.agents.planner import Planner
from app.application.profiling import ProfilingService
from app.domain.errors import InvalidInputError
from app.domain.plan_spec import PlanSpec
from app.domain.planning import LLMUsageSummary, PlannerOutcome
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox
from app.worker.composition import build_registry
from app.worker.loop import Worker

pytestmark = pytest.mark.integration

CSV = (
    "tenure,charges,churn\n"
    + "\n".join(f"{i % 60},{10 + i % 90}.5,{i % 2}" for i in range(200))
    + "\n"
)

_CANDIDATE_SPEC = {
    "task_type": "binary_classification",
    "target": "churn",
    "feature_columns": ["tenure", "charges"],
    "model": {"model_key": "logistic_regression"},
    "validation": {"strategy": "stratified_kfold", "n_splits": 5},
    "metrics": ["pr_auc"],
    "primary_metric": "pr_auc",
    "is_baseline": False,
}


def _plans_json(features: list[str]) -> str:
    common = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": features,
        "validation": {"strategy": "stratified_kfold", "n_splits": 5},
        "metrics": ["pr_auc"],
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


def _revision_json(features: list[str], *, rationale: str = "Applied the requested change.") -> str:
    revised = {**_CANDIDATE_SPEC, "feature_columns": features}
    return json.dumps({"plans": [{**revised, "rationale": rationale}]})


# --- wiring: through the real API and the real worker -------------------------


def _worker(engine, app_settings, llm: StubLLM) -> Worker:  # type: ignore[no-untyped-def]
    return Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings, engine=engine, llm=llm, sandbox=InProcessSandbox()
        ),
        worker_id="human-revision-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=30,
    )


@pytest.fixture
def revisable_investigation(api: TestClient, login, app_settings, migrated_postgres_url: str):  # type: ignore[no-untyped-def]
    """A real investigation, planned by a real (stubbed) worker: one baseline,
    one candidate, both `PROPOSED`, nothing seeded by hand."""
    headers = login("human-revision@example.com")
    engine = create_engine(migrated_postgres_url)
    llm = StubLLM([_plans_json(["tenure", "charges"]), _revision_json(["tenure"])])
    worker = _worker(engine, app_settings, llm)
    try:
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
        assert created.status_code == 202, created.text
        investigation_id = created.json()["id"]

        worker.run_once()  # detect_leakage -> chains run_investigation
        worker.run_once()  # run_investigation -> two PROPOSED plan versions

        plans = api.get(f"/api/v1/investigations/{investigation_id}/plans", headers=headers).json()
        candidate = next(p for p in plans if p["spec"].get("is_baseline") is False)
        baseline = next(p for p in plans if p["spec"].get("is_baseline") is True)

        yield {
            "headers": headers,
            "engine": engine,
            "llm": llm,
            "worker": worker,
            "investigation_id": investigation_id,
            "candidate_version_id": candidate["id"],
            "baseline_version_id": baseline["id"],
        }
    finally:
        engine.dispose()


def test_the_worker_writes_a_new_proposed_version_from_a_real_job(
    api: TestClient, revisable_investigation
) -> None:
    """The end-to-end claim: a human's HTTP request produces a real v2,
    written by a worker that received nothing but a job row."""
    inv = revisable_investigation
    response = api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/revise",
        json={"requested_change": "drop the charges feature", "reason": "it looked noisy"},
        headers=inv["headers"],
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]

    with inv["engine"].begin() as connection:
        job_type = connection.execute(
            text("SELECT type FROM jobs WHERE id = :i"), {"i": job_id}
        ).scalar_one()
    assert job_type == "revise_plan"

    inv["worker"].run_once()  # revise_plan

    plans = api.get(
        f"/api/v1/investigations/{inv['investigation_id']}/plans", headers=inv["headers"]
    ).json()
    by_id = {p["id"]: p for p in plans}

    assert by_id[inv["candidate_version_id"]]["status"] == "SUPERSEDED"
    v2 = next(p for p in plans if p["version"] == 2)
    assert v2["status"] == "PROPOSED"
    assert v2["created_by"] == "user"
    assert v2["spec"]["feature_columns"] == ["tenure"]

    with inv["engine"].begin() as connection:
        human_revision_count = connection.execute(
            text("SELECT human_revision_count FROM investigations WHERE id = :i"),
            {"i": inv["investigation_id"]},
        ).scalar_one()
    assert human_revision_count == 1


def test_a_redelivered_job_does_not_produce_a_second_version(
    api: TestClient, revisable_investigation
) -> None:
    """At-least-once delivery: a second attempt at the same job must not spend
    a second turn of the human's revision budget."""
    inv = revisable_investigation
    api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/revise",
        json={"requested_change": "drop the charges feature", "reason": "it looked noisy"},
        headers=inv["headers"],
    )
    inv["worker"].run_once()  # revise_plan, first delivery

    with inv["engine"].begin() as connection:
        connection.execute(
            text(
                "UPDATE jobs SET status = 'QUEUED', attempts = 0, locked_by = NULL, "
                "lease_expires_at = NULL WHERE type = 'revise_plan'"
            )
        )
    inv["worker"].run_once()  # redelivered

    with inv["engine"].begin() as connection:
        version_count = connection.execute(
            text(
                "SELECT count(*) FROM plan_versions vp "
                "JOIN plans p ON p.id = vp.plan_id "
                "WHERE p.investigation_id = :i"
            ),
            {"i": inv["investigation_id"]},
        ).scalar_one()
        human_revision_count = connection.execute(
            text("SELECT human_revision_count FROM investigations WHERE id = :i"),
            {"i": inv["investigation_id"]},
        ).scalar_one()
    # baseline + superseded candidate + the one revision == 3, never 4.
    assert version_count == 3
    assert human_revision_count == 1


# --- HTTP-layer refusals, cheap enough to need no worker -----------------------


def test_revising_the_baseline_is_refused(api: TestClient, revisable_investigation) -> None:
    inv = revisable_investigation
    response = api.post(
        f"/api/v1/plans/{inv['baseline_version_id']}/revise",
        json={"requested_change": "use a different baseline", "reason": "x"},
        headers=inv["headers"],
    )
    assert response.status_code == 422, response.text


def test_revising_a_non_proposed_version_is_refused(
    api: TestClient, revisable_investigation
) -> None:
    inv = revisable_investigation
    approved = api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/approve", headers=inv["headers"]
    )
    assert approved.status_code == 202, approved.text

    response = api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/revise",
        json={"requested_change": "drop charges", "reason": "x"},
        headers=inv["headers"],
    )
    assert response.status_code == 409, response.text


def test_another_user_cannot_revise_your_plan(
    api: TestClient, revisable_investigation, login
) -> None:
    inv = revisable_investigation
    attacker = login(email="revision-attacker@example.com")
    response = api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/revise",
        json={"requested_change": "drop charges", "reason": "x"},
        headers=attacker,
    )
    assert response.status_code == 404


def test_revise_requires_authentication(api: TestClient, revisable_investigation) -> None:
    inv = revisable_investigation
    response = api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/revise",
        json={"requested_change": "drop charges", "reason": "x"},
    )
    assert response.status_code == 401


def test_exceeding_the_human_revision_budget_is_refused(
    api: TestClient, revisable_investigation
) -> None:
    """D3's budget, enforced before any job is even enqueued."""
    inv = revisable_investigation
    with inv["engine"].begin() as connection:
        connection.execute(
            text("UPDATE investigations SET human_revision_count = 2 WHERE id = :i"),
            {"i": inv["investigation_id"]},
        )

    response = api.post(
        f"/api/v1/plans/{inv['candidate_version_id']}/revise",
        json={"requested_change": "drop charges", "reason": "x"},
        headers=inv["headers"],
    )
    assert response.status_code == 409, response.text


def test_the_human_revision_budget_is_a_database_constraint(
    revisable_investigation,
) -> None:
    """D3, as a `CHECK` — the same backstop `revision_count`'s own test
    (`test_the_revision_budget_is_a_database_constraint`) exercises."""
    inv = revisable_investigation
    with (
        pytest.raises(IntegrityError, match="human_revision_count_check"),
        inv["engine"].begin() as connection,
    ):
        connection.execute(
            text("UPDATE investigations SET human_revision_count = 3 WHERE id = :i"),
            {"i": inv["investigation_id"]},
        )


# --- the deterministic gates, exercised directly -------------------------------


@pytest.fixture
def proposed_candidate(api: TestClient, login, migrated_postgres_url: str, app_settings):  # type: ignore[no-untyped-def]
    """A profiled investigation with one `PROPOSED`, non-baseline candidate,
    seeded directly — mirroring `test_plan_revision.py`'s
    `approved_investigation` fixture, PROPOSED rather than APPROVED."""
    headers = login("human-revision-direct@example.com")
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

    session = Session(engine, expire_on_commit=False)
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
    assert created.status_code == 202, created.text
    investigation_id = created.json()["id"]

    plan_id, version_id_ = uuid4(), uuid4()
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO plans (id, investigation_id) VALUES (:id, :inv)"),
            {"id": plan_id, "inv": investigation_id},
        )
        connection.execute(
            text(
                "INSERT INTO plan_versions (id, plan_id, version, spec, status, created_by) "
                "VALUES (:id, :plan, 1, :spec, 'PROPOSED', 'planner_agent')"
            ),
            {"id": version_id_, "plan": plan_id, "spec": json.dumps(_CANDIDATE_SPEC)},
        )
    engine.dispose()

    return {
        "investigation_id": UUID(investigation_id),
        "plan_version_id": version_id_,
    }


def _apply(
    engine,
    llm: StubLLM,
    *,
    plan_version_id,
    requested_change: str = "drop charges",
    reason: str = "noisy",
):
    with Session(engine, expire_on_commit=False) as session:
        service = plan_service_factory(Planner(llm))(session)
        return service.apply_human_revision(
            plan_version_id=plan_version_id, requested_change=requested_change, reason=reason
        )


def test_a_successful_revision_is_attributed_to_the_user(
    proposed_candidate, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)
    rationale = "Drop charges; it looked noisy, per the request."
    result = _apply(
        engine,
        StubLLM([_revision_json(["tenure"], rationale=rationale)]),
        plan_version_id=proposed_candidate["plan_version_id"],
    )
    engine.dispose()

    assert result is not None
    assert result.version.created_by == "user"
    assert result.version.status == "PROPOSED"
    assert result.version.version == 2
    assert "charges" in (result.version.rationale or "").lower()
    assert result.human_revision_count == 1


def test_the_gate_still_wins_a_leaking_column_is_rejected(
    proposed_candidate, migrated_postgres_url: str
) -> None:
    """§4's non-negotiable: "A human asking for a critically-leaking column
    is rejected, identically to the LLM." """
    engine = create_engine(migrated_postgres_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO dataset_findings "
                "(id, dataset_version_id, code, severity, column_name, detector, detector_version) "
                "SELECT :id, dataset_version_id, 'LEAKAGE_TARGET_DUPLICATE', 'critical', "
                "'charges', 'test', '1.0.0' FROM investigations WHERE id = :inv"
            ),
            {"id": uuid4(), "inv": proposed_candidate["investigation_id"]},
        )

    # The model tries to keep using the now-leaking column both times it is
    # asked — a plan `validate_plan` must reject on both the first attempt
    # and the reprompt.
    still_leaking = _revision_json(["tenure", "charges"])
    with pytest.raises(InvalidInputError):
        _apply(
            engine,
            StubLLM([still_leaking, still_leaking]),
            plan_version_id=proposed_candidate["plan_version_id"],
            requested_change="try scaling the features differently",
            reason="the candidate's score looked too good to be true",
        )

    with engine.begin() as connection:
        status = connection.execute(
            text("SELECT status FROM plan_versions WHERE id = :i"),
            {"i": proposed_candidate["plan_version_id"]},
        ).scalar_one()
    engine.dispose()
    # Rejected *before* anything was written: v1 is exactly as it was.
    assert status == "PROPOSED"


def test_a_second_call_after_success_is_a_no_op(
    proposed_candidate, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)
    revision = _revision_json(["tenure"])
    first = _apply(
        engine, StubLLM([revision]), plan_version_id=proposed_candidate["plan_version_id"]
    )
    assert first is not None

    second_llm = StubLLM([revision])
    second = _apply(engine, second_llm, plan_version_id=proposed_candidate["plan_version_id"])
    engine.dispose()

    assert second is None
    # Short-circuited before ever reaching the planner.
    assert second_llm.call_count == 0


def test_a_worker_that_finishes_late_does_not_duplicate_a_completed_revision(
    proposed_candidate, migrated_postgres_url: str
) -> None:
    """The race `generate_revision`'s own slowness makes possible: this
    worker's LLM call is still in flight when another worker — reaped and
    redelivered the same job while this one stalled — claims it and finishes
    first. The status check at the top of `apply_human_revision` only proves
    the version was `PROPOSED` *before* the slow call; simulated here by a
    fake planner that mutates the row mid-call, standing in for the second
    worker's entire commit happening while this call is in flight.
    """
    engine = create_engine(migrated_postgres_url)

    class _StaleWorkerPlanner:
        def generate(self, **_kwargs: object) -> PlannerOutcome:  # pragma: no cover - unused
            raise NotImplementedError

        def generate_revision(self, **_kwargs: object) -> PlannerOutcome:
            with engine.begin() as connection:
                connection.execute(
                    text("UPDATE plan_versions SET status = 'SUPERSEDED' WHERE id = :i"),
                    {"i": proposed_candidate["plan_version_id"]},
                )
            plan = PlanSpec.model_validate({**_CANDIDATE_SPEC, "feature_columns": ["tenure"]})
            return PlannerOutcome(
                plans=(plan,),
                validations=(),
                usage=LLMUsageSummary(),
                attempts=1,
                rationales=("a stale worker's late result",),
            )

    with Session(engine, expire_on_commit=False) as session:
        service = plan_service_factory(_StaleWorkerPlanner())(session)
        result = service.apply_human_revision(
            plan_version_id=proposed_candidate["plan_version_id"],
            requested_change="drop charges",
            reason="noisy",
        )

    with engine.begin() as connection:
        version_count = connection.execute(
            text(
                "SELECT count(*) FROM plan_versions vp "
                "JOIN plans p ON p.id = vp.plan_id "
                "WHERE p.investigation_id = :i"
            ),
            {"i": str(proposed_candidate["investigation_id"])},
        ).scalar_one()
    engine.dispose()

    assert result is None
    # Only the original version, now SUPERSEDED by the "other worker" —
    # never a second, superfluous PROPOSED version alongside it.
    assert version_count == 1


def test_no_planner_configured_is_refused(proposed_candidate, migrated_postgres_url: str) -> None:
    engine = create_engine(migrated_postgres_url)
    with Session(engine, expire_on_commit=False) as session:
        service = plan_service_factory(None)(session)
        with pytest.raises(InvalidInputError):
            service.apply_human_revision(
                plan_version_id=proposed_candidate["plan_version_id"],
                requested_change="drop charges",
                reason="noisy",
            )
    engine.dispose()
