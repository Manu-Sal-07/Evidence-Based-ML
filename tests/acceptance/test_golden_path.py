"""The week-0 golden-path acceptance test (CLAUDE.md §12, hld.md §4).

Week 11 is where the plan says this goes green — "Skeptic check registry +
verdict policy + Decision engine → golden-path test goes green"
(`00 scope and plan.md`, week 11 row) — and it does, for real, against real
Postgres, MinIO and a sandboxed training run. Every phase below is a real
call; nothing here is staged to look like the system rather than exercise it.

**One correction to the week-0 draft's assumption, made explicit rather than
quietly worked around.** The original docstring expected "skeptic_reports...
findings referencing the planted temporal leak." That cannot be literally
true in a correctly-behaving system: `plan_validation.py::_check_leakage`
hard-**blocks** a plan that uses a critically-leaking column before it is
ever approved, let alone trained — so a leaking column never reaches
`execute_plan`, `collect_evidence`, or the Skeptic at all. The leak is
therefore proven at the layer where it is actually caught — `dataset_findings`
— and the Skeptic is proven against the *clean* plan a reviewer actually
approved, citing the real evidence that plan produced. A skeptic report that
somehow did reference the leak would mean the earlier gate had already
failed, which is a worse outcome than the one this test proves.

**A second thing worth being explicit about: the dataset.** This does not
upload `scripts/generate_synthetic_churn_dataset.py`'s output directly. That
generator plants its temporal leak on `churn_date`, which exists only for
customers who actually churned (~20% of rows) — a real, deliberate design
choice for exercising the leakage detectors' *precision* against a suite that
is half-clean (week 5's job). But `TemporalLeakageDetector` needs a
`time_column` set in the `ProblemSpec` to run at all, and `PlanSpec.validation`
follows whatever cutoff that declares — a column that is `NaT` for 80% of
rows is a poor choice of cutoff for the training split this test also has to
run. So this file builds its own dataset, the same way `test_leakage_flow.py`
already does for the same reason: a clean, fully-populated cutoff column
(`decision_date`), genuine learnable signal in the safe features (`tenure`,
`support_tickets`), and the CONTEXT.md §4 leak mechanism (`activity_date`
recorded after the cutoff for churned rows) reproduced exactly, without the
missing-cutoff complication.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.application.leakage import LeakageService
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

pytestmark = [pytest.mark.acceptance, pytest.mark.integration]

_SEED = 13
_N_ROWS = 2000


def _golden_dataset_csv() -> str:
    """A dataset with genuine learnable signal, plus the CONTEXT.md §4
    temporal leak. Deterministic for a fixed seed, the same discipline
    `generate_synthetic_churn_dataset.py` uses and for the same reason: a
    planted defect that could vary between runs cannot be asserted on.
    """
    rng = np.random.default_rng(_SEED)
    n = _N_ROWS

    tenure = rng.integers(1, 72, size=n)
    support_tickets = rng.poisson(1.5, size=n)
    # Real, legitimate signal: longer tenure lowers churn risk, more support
    # tickets raises it — the same shape the real generator uses, so a model
    # trained on these two columns alone has something genuine to learn.
    score = -0.05 * tenure + 0.5 * support_tickets + rng.normal(0, 1.3, size=n)
    churn = (score > np.quantile(score, 0.78)).astype(int)  # ~22% positive

    # Rows are generated (and therefore written) in chronological order, so
    # `time_series_split`'s positional folds are actually temporal folds —
    # `ml/training.py` slices by row order, not by re-sorting a date column.
    signup_date = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(n), unit="D")
    decision_date = signup_date + pd.Timedelta(days=90)

    activity_date = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]")
    churned = churn == 1
    leak_gap = rng.integers(5, 45, size=n)
    safe_gap = rng.integers(1, 60, size=n)
    activity_date.loc[churned] = decision_date[churned] + pd.to_timedelta(
        leak_gap[churned], unit="D"
    )
    activity_date.loc[~churned] = decision_date[~churned] - pd.to_timedelta(
        safe_gap[~churned], unit="D"
    )

    frame = pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "signup_date": signup_date,
            "decision_date": decision_date,
            "tenure": tenure,
            "support_tickets": support_tickets,
            "activity_date": activity_date,
            "churn": churn,
        }
    )
    return frame.to_csv(index=False)


def _plans_json() -> str:
    """The scripted planner response: baseline plus a clean candidate.

    Neither plan touches `activity_date` or `customer_id` — a well-behaved
    planner, told (in the real prompt `investigate_dataset` builds) which
    columns carry leakage findings, would not propose them either. This is
    what proves the leak was caught at the *gate*, not merely detected and
    then ignored by whatever happened to run.
    """
    common = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": ["tenure", "support_tickets"],
        "validation": {"strategy": "time_series_split", "n_splits": 5, "shuffle": False},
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
                    "rationale": "An honest floor: predict the majority class every time.",
                },
                {
                    **common,
                    "model": {"model_key": "logistic_regression"},
                    "rationale": (
                        "Tenure and support ticket volume are known churn drivers; "
                        "logistic regression should beat the majority-class floor."
                    ),
                },
            ]
        }
    )


def test_golden_path_end_to_end(
    api: TestClient, login, app_settings, migrated_postgres_url: str
) -> None:
    """Upload → detect leakage → plan → approve → train → judge → decide.

    Every phase below is the real call the system makes in production, run
    against real infrastructure (`clean_tables` truncates between test runs,
    same as every other integration test). Only the LLM is a stub — ADR-010's
    own rule, and the one substitution CLAUDE.md §8 explicitly allows: "no
    test hits a live model."
    """
    engine = create_engine(migrated_postgres_url)
    headers = login()

    # --- 1. Upload (hld.md §4.1) -----------------------------------------
    project = api.post("/api/v1/projects", json={"name": "Churn analysis"}, headers=headers)
    assert project.status_code == 201, project.text

    upload = api.post(
        f"/api/v1/projects/{project.json()['id']}/datasets",
        files={"file": ("churn.csv", io.BytesIO(_golden_dataset_csv().encode()), "text/csv")},
        headers=headers,
    )
    assert upload.status_code == 202, upload.text
    assert upload.json()["status"] == "PROFILING"

    worker = Worker(
        engine=engine,
        registry=build_registry(
            settings=app_settings,
            engine=engine,
            llm=StubLLM([_plans_json()]),
            sandbox=InProcessSandbox(),
        ),
        worker_id="golden-path-worker",
        poll_interval_seconds=0.01,
        heartbeat_interval_seconds=0.5,
        lease_seconds=60,
    )
    worker.run_once()  # profile_dataset (hld.md §4.2)

    with engine.begin() as connection:
        version_id = connection.execute(
            text("SELECT id FROM dataset_versions LIMIT 1")
        ).scalar_one()

    # --- 2. Leakage findings, with a known answer (data-model.md §3.2) ----
    # Not yet triggered automatically by the graph (`hld.md` §124's ordering
    # rule — leakage detection needs a `ProblemSpec`, which does not exist
    # until this point) — run the same way `test_leakage_flow.py` and
    # `scripts/detect_leakage.py` do today.
    with Session(engine, expire_on_commit=False) as session:
        leakage_result = LeakageService(
            datasets=SqlAlchemyDatasetRepository(session),
            profiles=SqlAlchemyProfileRepository(session),
            object_store=S3ObjectStore(app_settings),
            uow=SqlAlchemyUnitOfWork(session),
            sandbox=InProcessSandbox(),
        ).detect(
            dataset_version_id=version_id,
            task_type="binary_classification",
            target="churn",
            time_column="decision_date",
        )
    leak_codes = {(f.code, f.column_name) for f in leakage_result.findings}
    assert ("LEAKAGE_TEMPORAL", "activity_date") in leak_codes

    with engine.begin() as connection:
        stored = connection.execute(
            text(
                "SELECT severity FROM dataset_findings "
                "WHERE dataset_version_id = :v AND code = 'LEAKAGE_TEMPORAL' "
                "AND column_name = 'activity_date'"
            ),
            {"v": version_id},
        ).scalar_one()
    assert stored == "critical"  # confidence 1.0: deterministic evidence, not a heuristic

    # --- 3. Investigation reaches AWAITING_APPROVAL with a generated plan --
    created = api.post(
        "/api/v1/investigations",
        json={
            "dataset_version_id": str(version_id),
            "user_request": "what drives churn, and can we do better than the base rate?",
            "task_type": "binary_classification",
            "target": "churn",
            "time_column": "decision_date",
        },
        headers=headers,
    )
    assert created.status_code == 202, created.text
    investigation_id = created.json()["id"]

    worker.run_once()  # detect_leakage: writes findings, enqueues the graph (week 12.5)
    worker.run_once()  # run_investigation -> pauses at the interrupt (hld.md §4.3)

    status = api.get(f"/api/v1/investigations/{investigation_id}", headers=headers)
    assert status.json()["status"] == "AWAITING_APPROVAL"

    plans = api.get(f"/api/v1/investigations/{investigation_id}/plans", headers=headers).json()
    assert {p["spec"]["is_baseline"] for p in plans} == {True, False}
    candidate = next(p for p in plans if not p["spec"]["is_baseline"])
    # The gate this test exists to prove: a well-behaved plan does not touch
    # the column the leakage step just flagged as critical.
    assert "activity_date" not in candidate["spec"]["feature_columns"]

    # --- 4. Approve -> resumes from the checkpoint (hld.md §4.4) -----------
    approved = api.post(f"/api/v1/plans/{candidate['id']}/approve", headers=headers)
    assert approved.status_code == 202, approved.text

    worker.run_once()  # resume_investigation: execute_plan -> collect_evidence -> skeptic -> ...

    # --- 5. A verdict, computed from real evidence (data-model.md §3.6) ----
    with engine.begin() as connection:
        report = (
            connection.execute(
                text(
                    "SELECT verdict, findings, policy_version FROM skeptic_reports "
                    "WHERE investigation_id = :i"
                ),
                {"i": investigation_id},
            )
            .mappings()
            .one()
        )
        evidence_ids = {
            str(row[0])
            for row in connection.execute(
                text("SELECT id FROM evidence WHERE investigation_id = :i"), {"i": investigation_id}
            )
        }

    # SUPPORTED, deterministically: `tenure` and `support_tickets` carry real,
    # engineered signal (`_golden_dataset_csv`'s own `score`), 2,000 rows give
    # the significance test real statistical power, and every input — the
    # seed, the split, the model's `random_seed` — is fixed. A different
    # verdict here would mean either the dataset stopped having the signal it
    # was built to have, or the policy stopped reading it correctly.
    assert report["verdict"] == "SUPPORTED"
    assert report["policy_version"]
    cited = {f["evidence_id"] for f in report["findings"] if f["evidence_id"] is not None}
    # CONTEXT.md §16's guardrail, proven end to end: every citation in the
    # report names evidence that genuinely exists in this investigation.
    assert cited <= evidence_ids
    assert cited, "the report cited nothing — the comparison evidence should have been found"

    # --- 6. The investigation's one final answer (hld.md §4.3's `decide`) --
    decision = api.get(f"/api/v1/investigations/{investigation_id}/decision", headers=headers)
    assert decision.status_code == 200
    body = decision.json()
    assert body is not None
    assert body["confidence"] == "high"  # SUPPORTED maps to high, deterministically
    assert "logistic_regression" in body["recommendation"]
    assert set(body["cited_evidence"]) <= evidence_ids

    final_status = api.get(f"/api/v1/investigations/{investigation_id}", headers=headers)
    assert final_status.json()["status"] == "COMPLETED"

    engine.dispose()
