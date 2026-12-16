"""Hand-written cross-validation loops: `for tr, va in splitter.split(X, y): fit; score`.

The commonest evaluation shape on Kaggle (16 of 30 pilot notebooks, docs/benchmark/kaggle-pilot.md)
and, until this, one edml could not replay. Each test runs a real traced script and a real replay
(no fakes), because every bug found so far on real notebooks was in the seam between the two.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.audit.analysis.runner import LocalAnalysisRunner
from app.audit.api import run_audit
from app.audit.judge.verdict import FindingStatus, Verdict
from app.audit.reconstruct.plan import ReconstructionPlan, build_plan
from app.audit.trace.model import PipelineTrace, fold_loops
from app.audit.trace.runner import LocalTraceRunner

DATA = """
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import {splitter}

X, y = make_classification(n_samples=600, n_features=8, weights=[0.85], random_state=0)
"""

#: The Kaggle shape: train *and* validation AUC printed per fold, then the mean.
LOOP = """
kf = {splitter}(n_splits=5, {extra}shuffle=True, random_state=0)
aucs = []
for fold, (tr, va) in enumerate(kf.split(X, y)):
    model = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
    train_auc = roc_auc_score(y[tr], model.predict_proba(X[tr])[:, 1])
    auc = roc_auc_score(y[va], model.predict_proba(X[va])[:, 1])
    print(f"fold {{fold}}: train {{train_auc:.4f}} valid {{auc:.4f}}")
    aucs.append(auc)
print(f"Mean AUC: {{np.mean(aucs)}}")
"""


def _script(splitter: str = "StratifiedKFold", extra: str = "", body: str | None = None) -> str:
    loop = body if body is not None else LOOP.format(splitter=splitter, extra=extra)
    return DATA.format(splitter=splitter) + loop


def _trace(code: str, tmp_path: Path) -> PipelineTrace:
    script = tmp_path / "nb.py"
    script.write_text(code, encoding="utf-8")
    trace = LocalTraceRunner(total_timeout=300).run(script)
    assert trace.ok and trace.artifact_dir, trace.error
    return trace


def _replay(code: str, tmp_path: Path) -> tuple[PipelineTrace, ReconstructionPlan, Any]:
    trace = _trace(code, tmp_path)
    plan = build_plan(trace.events, trace.claimed_score)
    try:
        return trace, plan, LocalAnalysisRunner(timeout=300).replay(Path(trace.artifact_dir), plan)
    finally:
        trace.discard_artifacts()


def test_the_printed_mean_of_a_fold_loop_is_the_claim_and_it_replays_exactly(tmp_path) -> None:
    trace, plan, result = _replay(_script(), tmp_path)

    assert trace.claimed_score is not None
    assert trace.claimed_score.metric == "fold:roc_auc_score"
    assert trace.claimed_score.source == "printed"
    assert plan.kind == "cv" and plan.fold_loop
    assert result.status == "reproduced", result.reason
    assert result.abs_diff is not None and result.abs_diff < 1e-9


def test_per_fold_training_scores_are_not_mistaken_for_the_validation_folds(tmp_path) -> None:
    trace = _trace(_script(), tmp_path)
    try:
        [loop] = fold_loops(trace.events)
        n = loop.split["x"]["rows"]
        assert len(loop.scored) == 5
        assert all(abs(e["y"]["rows"] - n / 5) <= 1 for e in loop.scored)
    finally:
        trace.discard_artifacts()


@pytest.mark.parametrize(
    ("splitter", "extra"),
    [("KFold", ""), ("RepeatedStratifiedKFold", "n_repeats=2, ")],
)
def test_inherited_split_methods_are_traced(splitter: str, extra: str, tmp_path) -> None:
    # KFold and RepeatedStratifiedKFold inherit `split`; patching only `cls.__dict__` missed them.
    body = LOOP.format(splitter=splitter, extra=extra)
    if splitter == "RepeatedStratifiedKFold":
        body = body.replace("shuffle=True, ", "")
    _, plan, result = _replay(_script(splitter, body=body), tmp_path)

    assert plan.fold_loop, plan.reasons
    assert result.status == "reproduced", result.reason


def test_a_loop_whose_split_was_given_no_y_is_unverifiable_not_guessed(tmp_path) -> None:
    body = LOOP.format(splitter="KFold", extra="").replace("kf.split(X, y)", "kf.split(X)")
    _, plan, result = _replay(_script("KFold", body=body), tmp_path)

    assert plan.fold_loop
    assert result.status == "unverifiable"
    assert "without y" in (result.reason or "")


def test_a_step_fitted_inside_the_loop_is_refused_rather_than_skipped(tmp_path) -> None:
    body = LOOP.format(splitter="StratifiedKFold", extra="").replace(
        "    model = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])\n",
        "    from sklearn.preprocessing import StandardScaler\n"
        "    sc = StandardScaler(); Xtr = sc.fit_transform(X[tr])\n"
        "    model = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])\n",
    )
    _, plan, _ = _replay(_script(body=body), tmp_path)

    assert plan.kind == "unverifiable"
    assert "inside each fold" in plan.reasons[0]


SMOTE_BEFORE_THE_LOOP = """
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

X, y = make_classification(
    n_samples=800, n_features=10, n_informative=3, weights=[0.9], flip_y=0.05, random_state=1
)
X, y = SMOTE(random_state=0).fit_resample(X, y)   # the bug: synthetic rows leak across folds
aucs = []
for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(X, y):
    model = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1).fit(X[tr], y[tr])
    aucs.append(roc_auc_score(y[va], model.predict_proba(X[va])[:, 1]))
print(f"CV AUC: {np.mean(aucs)}")
"""


def test_a_bug_before_a_fold_loop_is_found_measured_and_confirmed(tmp_path) -> None:
    notebook = tmp_path / "smote_loop.py"
    notebook.write_text(SMOTE_BEFORE_THE_LOOP, encoding="utf-8")

    result = run_audit(notebook, use_llm=False)

    assert result.verdict is Verdict.INFLATED, (result.notes, result.findings)
    [finding] = [f for f in result.findings if f.intervention == "MOVE_RESAMPLING_INTO_FOLDS"]
    assert finding.status is FindingStatus.CONFIRMED
    assert finding.ci_low is not None and finding.ci_low > 0
    assert result.corrected_score is not None
    assert result.corrected_score < result.claimed_score - 0.01  # type: ignore[operator]


def test_a_clean_fold_loop_is_trustworthy(tmp_path) -> None:
    notebook = tmp_path / "clean_loop.py"
    notebook.write_text(_script(), encoding="utf-8")

    result = run_audit(notebook, use_llm=False)

    assert result.verdict is Verdict.TRUSTWORTHY, (result.notes, result.findings)
    assert result.replay is not None and result.replay.status == "reproduced"
