"""A score reported only through `classification_report` is a claim edml can reproduce.

ADR-034 found 3 of 11 "no claimed score" cases printed nothing but `classification_report`. Its
accuracy row is `accuracy_score` on the same labels, so it is recorded as exactly that. Real traced
scripts and a real replay, as in test_fold_loop.py.
"""

from __future__ import annotations

from pathlib import Path

from app.audit.analysis.runner import LocalAnalysisRunner
from app.audit.api import run_audit
from app.audit.trace.runner import LocalTraceRunner

SCRIPT = """
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

X, y = make_classification(n_samples=500, n_features=6, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
model = LogisticRegression(max_iter=1000).fit(X_tr, y_tr)
print(classification_report(y_te, model.predict(X_te){extra}))
"""


def _audit(tmp_path: Path, extra: str = ""):  # type: ignore[no-untyped-def]
    script = tmp_path / "train.py"
    script.write_text(SCRIPT.format(extra=extra), encoding="utf-8")
    return run_audit(
        script,
        repeats=2,
        trace_runner=LocalTraceRunner(total_timeout=300),
        analysis_runner=LocalAnalysisRunner(),
    )


def test_the_reports_accuracy_is_the_claimed_score_and_it_replays(tmp_path: Path) -> None:
    result = _audit(tmp_path)

    assert result.replay.coverage.metric == "accuracy_score"
    assert result.replay.status == "reproduced", result.replay.reason


def test_a_dict_report_is_claimed_too(tmp_path: Path) -> None:
    result = _audit(tmp_path, ", output_dict=True")

    assert result.replay.status == "reproduced", result.replay.reason


def test_a_weighted_report_claims_nothing_rather_than_a_wrong_number(tmp_path: Path) -> None:
    result = _audit(tmp_path, ", sample_weight=[1.0 + (i % 3) for i in range(len(y_te))]")

    assert result.claimed_score is None
