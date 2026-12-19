"""The trace hooks (ADR-014/015, Week 1): they must observe, never alter.

Every test runs the user code in a **subprocess**. The hooks monkeypatch
scikit-learn globally; doing that in the pytest process would change every
later test in the session.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures" / "notebooks"
SCORE = re.compile(r"ROC AUC:\s*([0-9.]+)")

DEMO = textwrap.dedent(
    """
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    X, y = make_classification(n_samples=200, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    m = LogisticRegression().fit(Xtr, ytr)
    print("ROC AUC:", round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 6))
    """
)


def _run_traced(script: Path, out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "app.audit.trace.script_runner", "--out", str(out), str(script)],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _events(out: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    return sorted((r for r in rows if r["seq"] >= 0), key=lambda r: r["seq"])


def _notebook_as_script(name: str, dest: Path) -> Path:
    nb = json.loads((FIXTURES / f"{name}.ipynb").read_text(encoding="utf-8"))
    code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    dest.write_text(code, encoding="utf-8")
    return dest


def test_hooks_record_the_split_the_fit_and_the_score(tmp_path: Path) -> None:
    script = tmp_path / "demo.py"
    script.write_text(DEMO, encoding="utf-8")
    out = tmp_path / "trace.jsonl"

    done = _run_traced(script, out)

    assert done.returncode == 0, done.stderr
    top = [e for e in _events(out) if e["depth"] == 0]
    calls = [(e["call"], e.get("cls") or e.get("metric")) for e in top]
    assert ("train_test_split", None) in calls
    assert ("fit", "LogisticRegression") in calls
    assert ("predict_proba", "LogisticRegression") in calls
    assert ("roc_auc_score", "roc_auc_score") in calls
    fit = next(e for e in top if e["call"] == "fit")
    assert fit["x"]["rows"] == 140 and fit["x"]["columns"] == 20
    auc = next(e for e in top if e["call"] == "roc_auc_score")
    assert f"{auc['value']:.6f}" in done.stdout


def test_observation_does_not_change_the_result(tmp_path: Path) -> None:
    """Invariant 1. The same script, with and without hooks, prints the same
    score to the last digit."""
    script = tmp_path / "demo.py"
    script.write_text(DEMO, encoding="utf-8")
    plain = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=180, check=True
    )
    traced = _run_traced(script, tmp_path / "t.jsonl")

    assert traced.stdout.strip() == plain.stdout.strip()


def test_a_script_that_raises_still_leaves_a_usable_partial_trace(tmp_path: Path) -> None:
    """Invariant 2: the log is flushed per event, so a failure (or a kill)
    mid-run keeps everything recorded before it."""
    script = tmp_path / "boom.py"
    script.write_text(
        DEMO.replace('print("ROC AUC:"', 'raise RuntimeError("after the fit"); print("ROC AUC:"'),
        encoding="utf-8",
    )
    out = tmp_path / "trace.jsonl"

    done = _run_traced(script, out)

    assert done.returncode != 0 and "after the fit" in done.stderr
    assert any(e["call"] == "fit" and e.get("cls") == "LogisticRegression" for e in _events(out))


def test_availability_descriptors_are_not_replaced(tmp_path: Path) -> None:
    """`Pipeline.predict_proba` is guarded by sklearn's `available_if`. A hook
    that swapped it for a plain function would make `hasattr` lie for a
    pipeline whose last step has no `predict_proba`."""
    script = tmp_path / "avail.py"
    script.write_text(
        textwrap.dedent(
            """
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import LinearSVC
            pipe = make_pipeline(StandardScaler(), LinearSVC())
            print("has_predict_proba:", hasattr(pipe, "predict_proba"))
            """
        ),
        encoding="utf-8",
    )

    done = _run_traced(script, tmp_path / "t.jsonl")

    assert done.returncode == 0, done.stderr
    assert "has_predict_proba: False" in done.stdout


@pytest.mark.parametrize(
    "name",
    [
        "clean",
        "fit_before_split",
        "smote_before_split",
        "entity_overlap",
        "time_leak",
        "post_outcome_column",
    ],
)
def test_every_golden_fixture_traces_and_prints_its_claimed_score(
    name: str, tmp_path: Path
) -> None:
    """Week 1's exit, script half: all six fixtures produce a trace, and the
    traced run prints the same claimed score as `truth.json` recorded."""
    script = _notebook_as_script(name, tmp_path / f"{name}.py")
    out = tmp_path / "trace.jsonl"

    done = _run_traced(script, out)

    assert done.returncode == 0, done.stderr
    truth = json.loads((FIXTURES.parent / "truth.json").read_text(encoding="utf-8"))
    recorded = next(r for r in truth["fixtures"] if r["name"] == name)
    printed = float(SCORE.search(done.stdout).group(1))  # type: ignore[union-attr]
    assert printed == pytest.approx(recorded["claimed_score"], abs=0.005)
    events = _events(out)
    # Some fixtures fit directly; others hand the estimator to
    # `cross_val_score`, where the fits are nested at depth 1. Either way the
    # trace must show an estimator being fitted and an evaluation happening.
    assert any(e["call"] == "fit" for e in events)
    assert any(e["call"] in ("roc_auc_score", "cross_val_score") for e in events)


def test_the_smote_fixture_records_the_resampler(tmp_path: Path) -> None:
    script = _notebook_as_script("smote_before_split", tmp_path / "s.py")
    out = tmp_path / "trace.jsonl"

    assert _run_traced(script, out).returncode == 0
    events = _events(out)
    resample = next(e for e in events if e["call"] == "fit_resample" and e["depth"] == 0)
    split = next(e for e in events if e["call"] == "train_test_split")
    assert resample["cls"] == "SMOTE"
    # The structural fact the week-2 check needs: resampling came first.
    assert resample["seq"] < split["seq"]
    assert resample["x_out"]["rows"] > resample["x"]["rows"]


def test_the_fit_before_split_fixture_shows_full_data_fits_preceding_the_split(
    tmp_path: Path,
) -> None:
    """The fact week 2's structural check reads: inherited `fit_transform`
    (from `TransformerMixin`) is traced, on all 300 rows, before the split.
    This is the test that caught hooks patching only a class's own `__dict__`."""
    script = _notebook_as_script("fit_before_split", tmp_path / "f.py")
    out = tmp_path / "trace.jsonl"

    assert _run_traced(script, out).returncode == 0
    top = [e for e in _events(out) if e["depth"] == 0]
    split = next(e for e in top if e["call"] == "train_test_split")
    early = [e for e in top if e["call"] == "fit_transform" and e["seq"] < split["seq"]]

    assert [e["cls"] for e in early] == ["StandardScaler", "SelectKBest"]
    assert all(e["x"]["rows"] == 300 for e in early)


def test_samplers_are_traced_when_imblearns_test_helper_cannot_import(tmp_path: Path) -> None:
    """imbalanced-learn 0.10's `utils.testing` imports pytest at module level; without pytest
    (as in a trace image) the hooks once traced no sampler at all, and an oversample before the
    split read as TRUSTWORTHY. Simulated here by making that module unimportable."""
    script = tmp_path / "s.py"
    script.write_text(
        textwrap.dedent(
            """
            from imblearn.over_sampling import RandomOverSampler
            from sklearn.datasets import make_classification
            from sklearn.model_selection import train_test_split
            X, y = make_classification(n_samples=200, weights=[0.9], random_state=0)
            Xs, ys = RandomOverSampler(random_state=0).fit_resample(X, y)
            train_test_split(Xs, ys, random_state=0)
            """
        ),
        encoding="utf-8",
    )
    out = tmp_path / "trace.jsonl"
    boot = (
        "import runpy, sys; sys.modules['imblearn.utils.testing'] = None; "
        f"sys.argv = ['script_runner', '--out', {str(out)!r}, {str(script)!r}]; "
        "runpy.run_module('app.audit.trace.script_runner', run_name='__main__')"
    )
    done = subprocess.run(
        [sys.executable, "-c", boot], capture_output=True, text=True, timeout=180, check=False
    )

    assert done.returncode == 0, done.stderr[-2000:]
    resample = [e for e in _events(out) if e["call"] == "fit_resample"]
    assert [e["cls"] for e in resample] == ["RandomOverSampler"]


def test_parallel_work_that_ships_a_traced_function_to_workers_still_runs(tmp_path: Path) -> None:
    """joblib pickles the functions it sends to worker processes, by reference when the name
    resolves to the same object. The hooks once gave each module its own wrapper, so
    `cross_val_predict` (sent by StackingClassifier) and a scorer built from `f1_score` were
    pickled by value instead, closures and thread-local state included, and failed with
    "Could not pickle the task" on a real notebook (2026-12-19)."""
    script = tmp_path / "s.py"
    script.write_text(
        textwrap.dedent(
            """
            from sklearn.datasets import make_classification
            from sklearn.ensemble import StackingClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import f1_score, make_scorer
            from sklearn.model_selection import GridSearchCV
            from sklearn.tree import DecisionTreeClassifier
            X, y = make_classification(n_samples=300, random_state=0)
            StackingClassifier(
                estimators=[("t", DecisionTreeClassifier(random_state=0))],
                final_estimator=LogisticRegression(), cv=3, n_jobs=2,
            ).fit(X, y)
            GridSearchCV(
                DecisionTreeClassifier(random_state=0), {"max_depth": [2, 3]},
                scoring=make_scorer(f1_score), cv=3, n_jobs=2,
            ).fit(X, y)
            print("PARALLEL OK")
            """
        ),
        encoding="utf-8",
    )
    out = tmp_path / "trace.jsonl"

    done = _run_traced(script, out)

    assert done.returncode == 0, done.stderr[-2000:]
    assert "PARALLEL OK" in done.stdout
    calls = [e["call"] for e in _events(out)]
    # Traced in the parent: the work the workers do is untraced, which nothing downstream needs.
    assert "fit" in calls
