"""`edml audit` prints a verdict, not a dozen LangGraph serializer warnings."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from app.audit.analysis.runner import LocalAnalysisRunner
from app.audit.api import run_audit
from app.audit.trace.runner import LocalTraceRunner

SCRIPT = """
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
X, y = make_classification(n_samples=300, n_features=5, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
m = LogisticRegression().fit(X_tr, y_tr)
print(accuracy_score(y_te, m.predict(X_te)))
"""


def test_an_audit_logs_no_unregistered_type_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    script = tmp_path / "train.py"
    script.write_text(SCRIPT, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        result = run_audit(
            script,
            repeats=2,
            trace_runner=LocalTraceRunner(total_timeout=300),
            analysis_runner=LocalAnalysisRunner(),
        )

    assert result.replay.status == "reproduced"
    assert not [r for r in caplog.records if "unregistered type" in r.getMessage()]
