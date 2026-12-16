"""One model per target, then the average: the multi-label Kaggle shape (e.g. seven steel-plate
fault types, each scored, then `np.mean(scores)` reported). Real traces, real replays."""

from __future__ import annotations

from pathlib import Path

from app.audit.analysis.runner import LocalAnalysisRunner
from app.audit.api import run_audit
from app.audit.judge.verdict import FindingStatus, Verdict
from app.audit.reconstruct.plan import build_plan
from app.audit.trace.model import _printed_exactly, target_means
from app.audit.trace.runner import LocalTraceRunner

TARGETS = """
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

X, base = make_classification(n_samples=500, n_features=8, random_state=0)
rng = np.random.default_rng(0)
targets = {f"t{i}": np.where(rng.random(len(base)) < 0.1 * i, 1 - base, base) for i in range(3)}
"""

PER_TARGET_CV = (
    TARGETS
    + """
scores = []
for name, t in targets.items():
    auc = cross_val_score(LogisticRegression(), X, t, scoring="roc_auc", cv=5).mean()
    print(name, round(auc, 3))
    scores.append(auc)
print(np.mean(scores))
"""
)

PER_TARGET_HOLDOUT = (
    TARGETS
    + """
aucs = []
for name, t in targets.items():
    X_tr, X_te, y_tr, y_te = train_test_split(X, t, test_size=0.2, random_state=42)
    model = LogisticRegression().fit(X_tr, y_tr)
    aucs.append(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))
print("Mean AUC:", np.mean(aucs))
"""
)


def _replay(code: str, tmp_path: Path):
    script = tmp_path / "nb.py"
    script.write_text(code, encoding="utf-8")
    trace = LocalTraceRunner(total_timeout=300).run(script)
    assert trace.ok and trace.artifact_dir, trace.error
    plan = build_plan(trace.events, trace.claimed_score)
    try:
        return trace, plan, LocalAnalysisRunner(timeout=300).replay(Path(trace.artifact_dir), plan)
    finally:
        trace.discard_artifacts()


def test_a_mean_of_per_target_cross_validations_is_claimed_and_replayed(tmp_path) -> None:
    trace, plan, result = _replay(PER_TARGET_CV, tmp_path)

    assert trace.claimed_score is not None
    assert trace.claimed_score.metric == "mean:cv:roc_auc"
    assert len(plan.targets) == 3 and plan.kind == "cv"
    assert len({t.split_seq for t in plan.targets}) == 3, "each target replays its own call"
    assert result.status == "reproduced", result.reason


def test_a_mean_of_per_target_holdouts_replays_each_targets_own_split(tmp_path) -> None:
    # The mehakiftikhar shape: was "could not be traced back", because only the first split
    # was ever tried.
    trace, plan, result = _replay(PER_TARGET_HOLDOUT, tmp_path)

    assert trace.claimed_score is not None
    assert trace.claimed_score.metric == "mean:roc_auc_score"
    assert len(plan.targets) == 3 and plan.kind == "holdout"
    assert len({t.split_seq for t in plan.targets}) == 3
    assert result.status == "reproduced", result.reason


LEAK_PER_TARGET = """
import numpy as np
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(3)
X = rng.normal(size=(300, 300))
signal = X[:, 0] + rng.normal(scale=2.0, size=300)
targets = [(signal + rng.normal(scale=s, size=300) > 0).astype(int) for s in (0.5, 1.0, 1.5)]
aucs = []
for t in targets:
    Xs = SelectKBest(k=20).fit_transform(X, t)          # the bug: selected on every row
    X_tr, X_te, y_tr, y_te = train_test_split(Xs, t, test_size=0.3, random_state=0)
    model = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    aucs.append(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))
print(f"mean AUC over targets: {np.mean(aucs):.4f}")
"""


def test_a_leak_repeated_for_every_target_is_confirmed_on_the_average(tmp_path) -> None:
    notebook = tmp_path / "leak_targets.py"
    notebook.write_text(LEAK_PER_TARGET, encoding="utf-8")

    result = run_audit(notebook, use_llm=False)

    assert result.verdict is Verdict.INFLATED, (result.notes, result.findings)
    [finding] = [f for f in result.findings if f.intervention == "MOVE_TRANSFORMERS_INTO_FOLDS"]
    assert finding.status is FindingStatus.CONFIRMED
    assert result.corrected_score is not None and result.claimed_score is not None
    assert result.corrected_score < result.claimed_score - 0.05


def _metric(seq: int, value: float, fp: str, rows: int = 100) -> dict:
    return {"seq": seq, "depth": 0, "metric": "roc_auc_score", "value": value,
            "y": {"fp": fp, "rows": rows}}  # fmt: skip


def test_scores_on_the_same_target_are_never_averaged_as_if_targets() -> None:
    same = [_metric(1, 0.8, "a"), _metric(2, 0.9, "a")]
    distinct = [_metric(1, 0.8, "a"), _metric(2, 0.9, "b")]
    uneven = [_metric(1, 0.8, "a", 100), _metric(2, 0.9, "b", 400)]

    assert target_means(same) == []
    assert target_means(uneven) == []
    [(_, mean, metric, values)] = target_means(distinct)
    assert metric == "mean:roc_auc_score" and values == (0.8, 0.9)
    assert abs(mean - 0.85) < 1e-12


def test_a_mean_must_match_a_number_printed_to_its_own_precision() -> None:
    assert _printed_exactly(0.89977, ["0.8998"])
    assert not _printed_exactly(0.8993, ["0.8998"])  # within 0.005, not the printed rounding
    assert not _printed_exactly(0.90, ["0.9"])  # too few decimals to identify anything
