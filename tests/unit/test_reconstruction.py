"""Week 2 reconstruction: the unchanged replay must reproduce each fixture's claimed score.

Each fixture is traced for real, planned (pure), then replayed in the analysis worker
subprocess. A replay outside 0.005 would make structural interventions UNVERIFIABLE, so
all six reproducing is the week-2 exit for this stage.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.audit.analysis.models import FIDELITY_TOLERANCE, ReplayResult
from app.audit.analysis.runner import LocalAnalysisRunner, read_result
from app.audit.reconstruct.plan import ReconstructionPlan, build_plan
from app.audit.trace.model import PipelineTrace
from app.audit.trace.runner import LocalTraceRunner

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures" / "notebooks"
NAMES = [
    "clean",
    "fit_before_split",
    "smote_before_split",
    "entity_overlap",
    "time_leak",
    "post_outcome_column",
]
EXPECTED_KIND = {"fit_before_split": "holdout", "smote_before_split": "holdout"}


def _script(name: str, dest: Path) -> Path:
    nb = json.loads((FIXTURES / f"{name}.ipynb").read_text(encoding="utf-8"))
    dest.write_text(
        "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"),
        encoding="utf-8",
    )
    return dest


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, PipelineTrace]]:
    work = tmp_path_factory.mktemp("recon")
    runner = LocalTraceRunner(total_timeout=600)
    out = {n: runner.run(_script(n, work / f"{n}.py")) for n in NAMES}
    yield out
    for trace in out.values():
        trace.discard_artifacts()


@pytest.fixture(scope="module")
def results(traces: dict[str, PipelineTrace]) -> dict[str, tuple[ReconstructionPlan, ReplayResult]]:
    runner = LocalAnalysisRunner(timeout=300)
    out = {}
    for name, trace in traces.items():
        plan = build_plan(trace.events, trace.claimed_score)
        assert trace.artifact_dir is not None
        out[name] = (plan, runner.replay(Path(trace.artifact_dir), plan))
    return out


@pytest.mark.parametrize("name", NAMES)
def test_every_fixture_reproduces_its_claimed_score_within_tolerance(name, results) -> None:
    _, result = results[name]

    assert result.status == "reproduced", result.reason
    assert result.abs_diff is not None and result.abs_diff <= FIDELITY_TOLERANCE
    assert result.structural_interventions_allowed


@pytest.mark.parametrize("name", NAMES)
def test_plan_kind_matches_how_the_notebook_splits(name, results) -> None:
    plan, result = results[name]

    assert plan.kind == EXPECTED_KIND.get(name, "cv")
    assert result.coverage.split_kind == plan.kind
    assert result.coverage.final_estimator is not None


def test_a_holdout_with_no_post_split_transform_reports_that_in_coverage(results) -> None:
    """fit_before_split trains on arrays already scaled and selected, so nothing is refit
    after the split. Coverage must say so rather than imply a clean pipeline."""
    plan, result = results["fit_before_split"]

    assert plan.post_split_seqs == ()
    assert result.coverage.post_split_steps == []


def test_no_claimed_score_is_unverifiable_not_a_guess() -> None:
    plan = build_plan([], None)

    result = LocalAnalysisRunner().replay(Path("."), plan)

    assert plan.kind == "unverifiable"
    assert result.status == "unverifiable"
    assert not result.structural_interventions_allowed


def test_a_missing_capture_is_unverifiable_with_a_reason(traces, tmp_path) -> None:
    trace = traces["clean"]
    plan = build_plan(trace.events, trace.claimed_score)

    result = LocalAnalysisRunner(timeout=120).replay(tmp_path, plan)

    assert result.status == "unverifiable"
    assert result.reason


def test_a_hostile_result_file_is_rejected_not_trusted(tmp_path) -> None:
    plan = ReconstructionPlan(kind="unverifiable", reasons=("x",))
    for body in (
        '{"status": "reproduced", "extra": 1}',
        "not json",
        '{"status": "reproduced", "replayed_score": "0.9"}',
    ):
        path = tmp_path / "r.json"
        path.write_text(body, encoding="utf-8")
        assert read_result(path, plan, FIDELITY_TOLERANCE).status == "unverifiable"
    path.write_text("x" * 2_000_000, encoding="utf-8")
    assert "large" in (read_result(path, plan, FIDELITY_TOLERANCE).reason or "")


#: Week-2 exit: each planted data bug yields exactly its finding; every other fixture yields none.
EXPECTED_DATA_FINDING = {
    "entity_overlap": ("ENTITY_OVERLAP", "GROUP_SPLIT"),
    "time_leak": ("TIME_ORDER_IGNORED", "TIME_SPLIT"),
    "post_outcome_column": ("TARGET_PROXY_COLUMN", "DROP_COLUMN"),
}


@pytest.mark.parametrize("name", NAMES)
def test_each_planted_data_bug_yields_its_finding_and_nothing_else(name, results) -> None:
    _, result = results[name]

    assert result.data is not None and result.data.skipped is None
    got = [(f.kind, f.intervention) for f in result.data.findings]
    assert got == ([EXPECTED_DATA_FINDING[name]] if name in EXPECTED_DATA_FINDING else []), (
        "the clean notebook especially must produce no hypothesis"
    )


# --- found on real Kaggle notebooks (docs/benchmark/kaggle-pilot.md, 2026-12-16) -------------

MULTICLASS_HOLDOUT = """
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
clf = LogisticRegression(max_iter=5000).fit(X_train, y_train)
auc = roc_auc_score(y_test, clf.predict_proba(X_test), multi_class="ovr", average="macro")
print(f"AUC: {auc}")
"""

ONE_CV_PER_TARGET = """
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

X, y = make_classification(n_samples=400, n_features=6, random_state=0)
easy = y
hard = np.where(np.random.default_rng(0).random(len(y)) < 0.35, 1 - y, y)
for target in (easy, hard):
    auc = cross_val_score(LogisticRegression(), X, target, scoring="roc_auc", cv=5).mean()
    print(auc)
"""


def _trace_and_replay(code: str, tmp_path: Path) -> tuple[PipelineTrace, ReconstructionPlan, Any]:
    script = tmp_path / "nb.py"
    script.write_text(code, encoding="utf-8")
    trace = LocalTraceRunner(total_timeout=300).run(script)
    assert trace.ok and trace.artifact_dir, trace.error
    plan = build_plan(trace.events, trace.claimed_score)
    try:
        return trace, plan, LocalAnalysisRunner(timeout=300).replay(Path(trace.artifact_dir), plan)
    finally:
        trace.discard_artifacts()


def test_a_multiclass_auc_is_replayed_with_the_users_own_arguments(tmp_path) -> None:
    # Was: "multi_class must be in ('ovo', 'ovr')", because the replay dropped the kwargs.
    _, plan, result = _trace_and_replay(MULTICLASS_HOLDOUT, tmp_path)

    assert plan.metric_kwargs == {"multi_class": "ovr", "average": "macro"}
    assert result.status == "reproduced", result.reason


def test_with_several_cv_calls_the_claimed_one_is_replayed(tmp_path) -> None:
    # Was: the first call replayed against the last call's score, reported as a divergence.
    trace, plan, result = _trace_and_replay(ONE_CV_PER_TARGET, tmp_path)

    cv_calls = [
        e for e in trace.events if e.get("depth") == 0 and e.get("call") == "cross_val_score"
    ]
    assert len(cv_calls) == 2
    claimed_call = next(
        e for e in cv_calls if abs(sum(e["scores"]) / len(e["scores"]) - plan.claimed_value) < 1e-9
    )
    assert plan.split_seq == claimed_call["seq"]
    assert result.status == "reproduced", result.reason


def test_metric_arguments_from_the_trace_are_allow_listed_scalars_only() -> None:
    from app.audit.reconstruct.plan import _safe_metric_kwargs

    hostile = {
        "multi_class": "ovr",
        "sample_weight": [1, 2],
        "__class__": "x",
        "average": {"nested": 1},
        "pos_label": 1,
    }
    assert _safe_metric_kwargs(hostile) == {"multi_class": "ovr", "pos_label": 1}
    assert _safe_metric_kwargs("not a dict") == {}


SMOTE_AFTER_THE_SPLIT = """
from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=800, n_features=8, weights=[0.85], random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)  # correct: train only
rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42).fit(X_train, y_train)
print("Accuracy:", accuracy_score(y_test, rf.predict(X_test)))
"""


def test_resampling_the_training_part_after_the_split_is_replayed(tmp_path) -> None:
    # Was "the final estimator's input could not be traced back" (a Kaggle bank-churn notebook):
    # the post-split chain followed transformers but not samplers.
    _, plan, result = _trace_and_replay(SMOTE_AFTER_THE_SPLIT, tmp_path)

    assert plan.kind == "holdout" and len(plan.post_split_seqs) == 1, plan.reasons
    assert result.status == "reproduced", result.reason


def test_resampling_after_the_split_is_not_reported_as_a_leak(tmp_path) -> None:
    from app.audit.api import run_audit
    from app.audit.judge.verdict import FindingStatus, Verdict

    notebook = tmp_path / "smote_after.py"
    notebook.write_text(SMOTE_AFTER_THE_SPLIT, encoding="utf-8")

    result = run_audit(notebook, use_llm=False)

    assert result.verdict is Verdict.TRUSTWORTHY, (result.notes, result.findings)
    assert not [f for f in result.findings if f.status is FindingStatus.CONFIRMED]
