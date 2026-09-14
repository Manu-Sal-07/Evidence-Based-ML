"""Run an investigation's graph up to the approval pause.

    uv run python scripts/run_investigation.py <investigation_id>

**No longer the way an investigation starts.** Week 8's queue took that over:
`POST /api/v1/investigations` enqueues a `run_investigation` job in the same
transaction that writes the investigation, and `app.worker` claims it. This
script now exists for demos and debugging — it is the only way to drive a run
with a *specific* scripted LLM response, which is what makes it readable as a
walkthrough.

**This process is meant to exit.** That is not incidental — it is the property
under test. When it returns, the graph is parked at the interrupt with its
state in Postgres and nothing of this run is left in memory. Resuming is
`scripts/resume_investigation.py`, and it shares nothing with this process but
the database.

The LLM is the stub adapter, seeded with a plan set built from the dataset's
own profile. No provider can be verified in this environment (week 6), and a
scripted response keeps the run reproducible — which is what makes this script
usable as a demo rather than only as a smoke test.
"""

from __future__ import annotations

import argparse
import json
import sys
from uuid import UUID

from sqlalchemy.orm import Session

from app.agents.composition import investigation_runner, plan_service_factory
from app.config import get_settings
from app.domain.errors import AppError
from app.infrastructure.db.engine import create_db_engine
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.logging import configure_logging


def _scripted_plans(engine, investigation_id: UUID) -> str:  # type: ignore[no-untyped-def]
    """Build a valid plan set for whatever dataset this investigation uses.

    Reads the real profile and the real findings so the plans reference
    columns that exist and avoid the ones that leak — the same constraints a
    model would have to satisfy. Anything less and the script would only
    demonstrate the happy path of a dataset it was hard-coded for.
    """
    with Session(engine, expire_on_commit=False) as session:
        service = plan_service_factory(None)(session)
        investigation = service.investigation_for_graph(investigation_id)
        profile = service.profile_for_graph(investigation.dataset_version_id)
        findings = service.findings_for_graph(investigation.dataset_version_id)

    spec = investigation.problem_spec or {}
    target = str(spec.get("target"))
    time_column = spec.get("time_column")
    leaking = {
        f.column_name
        for f in findings
        if f.code.startswith("LEAKAGE_") and f.severity == "critical" and f.column_name
    }

    features = [
        str(column["name"])
        for column in profile["columns"]
        if str(column["name"]) not in {target, time_column} | leaking
        and not column["is_empty"]
        and float(column.get("identifier_rate", 0.0)) < 0.99
    ][:8]

    validation = (
        {"strategy": "time_series_split", "n_splits": 5, "shuffle": False}
        if time_column
        else {"strategy": "stratified_kfold", "n_splits": 5}
    )
    common = {
        "task_type": spec.get("task_type"),
        "target": target,
        "feature_columns": features,
        "validation": validation,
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("investigation_id", type=UUID)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    engine = create_db_engine(settings)

    try:
        llm = StubLLM([_scripted_plans(engine, args.investigation_id)])
        with investigation_runner(settings=settings, engine=engine, llm=llm) as runner:
            outcome = runner.start(args.investigation_id)
    except AppError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        engine.dispose()

    print(
        json.dumps(
            {
                "investigation_id": str(outcome.investigation_id),
                "paused_for_approval": outcome.paused_for_approval,
                "errors": list(outcome.error_codes),
                "plan_version_ids": [str(i) for i in outcome.state.plan_version_ids],
                "critical_leakage_columns": outcome.state.critical_leakage_columns,
            },
            indent=2,
        )
    )
    if outcome.paused_for_approval:
        print(
            "\nThe graph is parked at the approval interrupt and this process is done.\n"
            "Approve a plan, then run: uv run python scripts/resume_investigation.py "
            f"{outcome.investigation_id}",
            file=sys.stderr,
        )
    return 1 if outcome.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
