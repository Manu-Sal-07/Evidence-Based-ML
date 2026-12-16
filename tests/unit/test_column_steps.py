"""Steps assigned into the frame before the split (`df["c"] = step.fit_transform(...)`).

Fingerprints cannot follow such a write, so these were raised as hypotheses and never tested
(two real Kaggle notebooks, docs/benchmark/kaggle-pilot.md). Real traces and real audits.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.audit.analysis.column_steps import _locate
from app.audit.api import run_audit
from app.audit.judge.verdict import FindingStatus, Verdict

LABEL_ENCODED = """
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

rng = np.random.default_rng(0)
n = 1200
df = pd.DataFrame({
    "geo": rng.choice(["France", "Spain", "Germany"], n),
    "gender": rng.choice(["Male", "Female"], n),
    "age": rng.integers(18, 80, n),
    "balance": rng.normal(50, 20, n),
})
df["exited"] = ((df["age"] > 50) ^ (rng.random(n) < 0.15)).astype(int)
enc = LabelEncoder()
df["geo"] = enc.fit_transform(df["geo"])          # fitted on every row, written into the frame
df["gender"] = enc.fit_transform(df["gender"])
X, y = df.drop(columns="exited"), df["exited"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(X_tr, y_tr)
print("Accuracy:", accuracy_score(y_te, rf.predict(X_te)))
"""

SUPERVISED_PROJECTION = """
import numpy as np, pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(7)
noise = rng.normal(size=(300, 250))
df = pd.DataFrame({"f0": rng.normal(size=300), "f1": rng.normal(size=300)})
df["target"] = (df["f0"] + rng.normal(scale=2.0, size=300) > 0).astype(int)
# The bug: a supervised projection of 250 noise columns, fitted with every row's label.
df["lda"] = LinearDiscriminantAnalysis().fit_transform(noise, df["target"]).ravel()
X, y = df[["f0", "f1", "lda"]], df["target"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
model = LogisticRegression().fit(X_tr, y_tr)
print("AUC:", roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))
"""

CHAIN = """
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(1)
df = pd.DataFrame(rng.normal(size=(800, 6)), columns=[f"m{i}" for i in range(6)])
df["y"] = (df["m0"] - df["m1"] + rng.normal(size=800) > 0).astype(int)
scaled = StandardScaler().fit_transform(df[[f"m{i}" for i in range(6)]])
df[["p0", "p1"]] = PCA(n_components=2, random_state=0).fit_transform(scaled)  # a chain
X, y = df[["m0", "m1", "p0", "p1"]], df["y"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=3)
print("Accuracy:", accuracy_score(y_te, LogisticRegression().fit(X_tr, y_tr).predict(X_te)))
"""

UNUSED_OUTPUT = """
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(2)
df = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
df["y"] = (df["a"] + rng.normal(size=600) > 0).astype(int)
_ = StandardScaler().fit_transform(df[["a", "b"]])   # fitted on all rows, result never used
X, y = df[list("abcd")], df["y"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=3)
print("Accuracy:", accuracy_score(y_te, LogisticRegression().fit(X_tr, y_tr).predict(X_te)))
"""


def _audit(code: str, tmp_path: Path):
    notebook = tmp_path / "nb.py"
    notebook.write_text(code, encoding="utf-8")
    return run_audit(notebook, use_llm=False)


def _move(result):
    [finding] = [f for f in result.findings if f.intervention == "MOVE_TRANSFORMERS_INTO_FOLDS"]
    return finding


def test_label_encoders_written_into_the_frame_are_measured_and_cleared(tmp_path) -> None:
    # The hardikgarg03 bank-churn shape. Was UNVERIFIABLE: "could not be traced".
    result = _audit(LABEL_ENCODED, tmp_path)

    assert _move(result).status is FindingStatus.CLEARED, _move(result).detail
    assert result.verdict is Verdict.TRUSTWORTHY, result.notes


def test_a_supervised_step_written_into_the_frame_is_confirmed_as_a_leak(tmp_path) -> None:
    result = _audit(SUPERVISED_PROJECTION, tmp_path)

    finding = _move(result)
    assert finding.status is FindingStatus.CONFIRMED, finding.detail
    assert finding.ci_low is not None and finding.ci_low > 0
    assert result.verdict is Verdict.INFLATED
    assert result.corrected_score is not None and result.claimed_score is not None
    assert result.corrected_score < result.claimed_score - 0.05


def test_a_chain_of_steps_written_into_the_frame_is_moved_as_one(tmp_path) -> None:
    result = _audit(CHAIN, tmp_path)

    assert _move(result).status in (FindingStatus.CLEARED, FindingStatus.SUSPECTED), _move(
        result
    ).detail


def test_a_step_whose_output_is_not_in_the_frame_stays_untested_with_its_reason(tmp_path) -> None:
    result = _audit(UNUSED_OUTPUT, tmp_path)

    finding = _move(result)
    assert finding.status is FindingStatus.UNVERIFIABLE
    assert "not among the model's input columns" in finding.detail.get("reason", "")
    assert result.verdict is Verdict.UNVERIFIABLE


def test_an_ambiguous_or_constant_match_identifies_nothing() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "c": [5, 5, 5]})
    assert _locate(np.array([[1], [2], [3]]), frame, set()) is None  # a or b?
    assert _locate(np.array([[5], [5], [5]]), frame, set()) is None  # constant
    assert _locate(np.array([[1], [2], [3]]), frame[["a", "c"]], set()) == ["a"]
