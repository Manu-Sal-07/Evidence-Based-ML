"""`PlanService.propose_revision_for_graph` against real Postgres.

Focused on the plan-lineage mechanics specifically: a revision is version
N+1 of the *same* `plan_id`, the version it replaces is superseded rather
than deleted, and `investigations.revision_count` is bumped atomically.
Training and judging a real candidate belongs to `test_skeptic_flow.py`;
this file seeds an already-approved version directly (the way
`test_plan_flow.py`'s `_seed_plan` seeds a proposed one) so the revision
mechanics can be tested without a container start.
"""

from __future__ import annotations

import io
import json
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.agents.composition import plan_service_factory
from app.agents.planner import Planner
from app.application.profiling import ProfilingService
from app.domain.errors import InvalidInputError
from app.domain.planning import PlannerRejectedError
from app.infrastructure.db.repositories import (
    SqlAlchemyDatasetRepository,
    SqlAlchemyProfileRepository,
    SqlAlchemyUnitOfWork,
)
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.storage.object_store import S3ObjectStore
from app.sandbox.inprocess import InProcessSandbox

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


def _revision_json() -> str:
    revised = {**_CANDIDATE_SPEC, "feature_columns": ["tenure"]}
    return json.dumps({"plans": [{**revised, "rationale": "Drop charges; it added no signal."}]})


@pytest.fixture
def approved_investigation(api: TestClient, login, migrated_postgres_url: str, app_settings):
    """A profiled, approved candidate — no training, no worker."""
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
                "INSERT INTO plan_versions "
                "(id, plan_id, version, spec, status, created_by, approved_by, approved_at) "
                "VALUES (:id, :plan, 1, :spec, 'APPROVED', 'planner_agent', "
                "(SELECT id FROM users LIMIT 1), now())"
            ),
            {"id": version_id_, "plan": plan_id, "spec": json.dumps(_CANDIDATE_SPEC)},
        )
    engine.dispose()

    return {
        "headers": headers,
        # A real `UUID`, not the JSON string the API returned — every call
        # site below passes this straight into a Python method that types
        # it `UUID`, the same as every other id a raw-SQL fixture hands to a
        # service in this suite.
        "investigation_id": UUID(investigation_id),
        "plan_id": str(plan_id),
        "approved_version_id": str(version_id_),
    }


def _propose_revision(engine, llm: StubLLM, *, investigation_id: UUID, findings: list[dict]):
    """Build the service, call it, and **close the session**.

    The `with` matters for the reason week 9 recorded: a service returned
    holding an open session leaks a connection idle in a transaction, and
    `clean_tables`' `TRUNCATE` then blocks forever — a suite that hangs
    rather than fails.
    """
    with Session(engine, expire_on_commit=False) as session:
        service = plan_service_factory(Planner(llm))(session)
        return service.propose_revision_for_graph(
            investigation_id=investigation_id, findings=findings
        )


_FINDINGS = [
    {
        "check": "statistical_significance",
        "code": "NOT_STATISTICALLY_SIGNIFICANT",
        "severity": "warning",
        "message": "not significant",
        "evidence_id": None,
        "detail": {"p_value": 0.4},
    }
]


def test_a_revision_is_a_new_version_of_the_same_plan(
    approved_investigation, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)
    result = _propose_revision(
        engine,
        StubLLM([_revision_json()]),
        investigation_id=approved_investigation["investigation_id"],
        findings=_FINDINGS,
    )
    engine.dispose()

    assert str(result.version.plan_id) == approved_investigation["plan_id"]
    assert result.version.version == 2
    assert result.version.status == "PROPOSED"
    assert result.version.created_by == "planner_agent"


def test_the_superseded_version_is_not_deleted(
    approved_investigation, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)
    _propose_revision(
        engine,
        StubLLM([_revision_json()]),
        investigation_id=approved_investigation["investigation_id"],
        findings=_FINDINGS,
    )

    with engine.begin() as connection:
        status = connection.execute(
            text("SELECT status FROM plan_versions WHERE id = :id"),
            {"id": approved_investigation["approved_version_id"]},
        ).scalar_one()
    engine.dispose()

    assert status == "SUPERSEDED"


def test_revision_count_is_bumped_and_status_returns_to_awaiting_approval(
    approved_investigation, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)
    result = _propose_revision(
        engine,
        StubLLM([_revision_json()]),
        investigation_id=approved_investigation["investigation_id"],
        findings=_FINDINGS,
    )

    assert result.revision_count == 1

    with engine.begin() as connection:
        row = (
            connection.execute(
                text("SELECT revision_count, status FROM investigations WHERE id = :id"),
                {"id": approved_investigation["investigation_id"]},
            )
            .mappings()
            .one()
        )
    engine.dispose()

    assert row["revision_count"] == 1
    assert row["status"] == "AWAITING_APPROVAL"


def test_a_second_revision_is_version_three_on_the_same_plan(
    approved_investigation, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)

    first = _propose_revision(
        engine,
        StubLLM([_revision_json()]),
        investigation_id=approved_investigation["investigation_id"],
        findings=_FINDINGS,
    )

    # Approve the revision directly (mirroring the app's own approve path)
    # so a second revision has something APPROVED to revise in turn.
    with engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE plan_versions SET status = 'APPROVED', "
                "approved_by = (SELECT id FROM users LIMIT 1), approved_at = now() "
                "WHERE id = :id"
            ),
            {"id": first.version.id},
        )

    second = _propose_revision(
        engine,
        StubLLM([_revision_json()]),
        investigation_id=approved_investigation["investigation_id"],
        findings=_FINDINGS,
    )
    engine.dispose()

    assert second.version.version == 3
    assert second.revision_count == 2
    assert str(second.version.plan_id) == approved_investigation["plan_id"]


def test_a_revision_that_claims_to_be_a_baseline_is_rejected(
    approved_investigation, migrated_postgres_url: str
) -> None:
    """The one new rule `generate_revision` adds beyond `generate`.

    The original baseline is untouched and still available —
    `ExecutionService._find_baseline` finds it on its own — so a model that
    proposes a second one is asked to try again, twice, then fails.
    """
    engine = create_engine(migrated_postgres_url)
    # A genuinely valid baseline plan — `PlanSpec` itself refuses
    # `is_baseline=True` paired with a non-baseline `model_key`, so a lazier
    # fixture (the original candidate spec with only `is_baseline` flipped)
    # would fail at the schema gate instead of exercising the rule this test
    # is actually about.
    baseline_claim = json.dumps(
        {
            "plans": [
                {
                    **_CANDIDATE_SPEC,
                    "model": {"model_key": "majority_class_baseline"},
                    "is_baseline": True,
                    "rationale": "x",
                }
            ]
        }
    )

    with pytest.raises(PlannerRejectedError) as excinfo:
        _propose_revision(
            engine,
            StubLLM([baseline_claim, baseline_claim]),
            investigation_id=approved_investigation["investigation_id"],
            findings=_FINDINGS,
        )
    engine.dispose()

    assert any(issue.code == "REVISION_MUST_NOT_BE_A_BASELINE" for issue in excinfo.value.issues)


def test_no_planner_configured_is_refused(
    approved_investigation, migrated_postgres_url: str
) -> None:
    engine = create_engine(migrated_postgres_url)
    with Session(engine, expire_on_commit=False) as session:
        service = plan_service_factory(None)(session)
        with pytest.raises(InvalidInputError):
            service.propose_revision_for_graph(
                investigation_id=approved_investigation["investigation_id"], findings=_FINDINGS
            )
    engine.dispose()
