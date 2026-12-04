"""The capture artifact (ADR-015 Rule 1, week 2).

Contents are inspected by a **child process**, never by the test process:
`capture.pkl` is a pickle written by code the audit does not trust, and the
rule that nothing outside a sandbox loads it applies to tests too.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import nbformat

from app.audit.trace.notebook_runner import run_notebook
from app.audit.trace.runner import LocalTraceRunner

DEMO = textwrap.dedent(
    """
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    X, y = make_classification(n_samples=200, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    m = LogisticRegression(C=0.5).fit(Xtr, ytr)
    print("ROC AUC:", round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4))
    """
)

INSPECT = textwrap.dedent(
    """
    import json, pickle, sys
    from pathlib import Path
    blobs = pickle.loads(Path(sys.argv[1]).read_bytes())
    out = {}
    for key, raw in blobs.items():
        item = pickle.loads(raw)
        if key.startswith("est:"):
            est = item["estimator"]
            out[key] = {"cls": type(est).__name__, "fitted": hasattr(est, "coef_"),
                        "C": est.get_params().get("C")}
        elif key.startswith("data:"):
            out[key] = {"shape": list(item.shape)}
        elif key.startswith("split:"):
            out[key] = {"test_size": item["test_size"], "n": len(item["arrays"])}
    print(json.dumps(out))
    """
)


def _inspect(artifact: Path) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", INSPECT, str(artifact)],
        capture_output=True, text=True, timeout=60, check=True,
    )  # fmt: skip
    return json.loads(done.stdout)


def test_the_capture_holds_unfitted_clones_the_data_and_the_split(tmp_path: Path) -> None:
    script = tmp_path / "demo.py"
    script.write_text(DEMO, encoding="utf-8")

    trace = LocalTraceRunner(total_timeout=120).run(script)

    assert trace.ok and trace.capture is not None and trace.artifact_dir is not None
    try:
        contents = _inspect(Path(trace.artifact_dir) / "capture.pkl")
        estimators = [v for k, v in contents.items() if k.startswith("est:")]
        assert estimators == [{"cls": "LogisticRegression", "fitted": False, "C": 0.5}]
        assert any(v.get("shape") == [140, 20] for v in contents.values())
        assert [v for k, v in contents.items() if k.startswith("split:")] == [
            {"test_size": 0.3, "n": 2}
        ]
        kinds = {item.kind for item in trace.capture.items}
        assert kinds == {"data", "estimator", "split"}
        assert all(item.error is None for item in trace.capture.items)
    finally:
        trace.discard_artifacts()


def test_an_unpicklable_step_costs_that_item_not_the_capture(tmp_path: Path) -> None:
    """A lambda inside a `FunctionTransformer` cannot be pickled. The audit
    must report that step as uncaptured, keep everything else, and not fail."""
    script = tmp_path / "lam.py"
    script.write_text(
        textwrap.dedent(
            """
            import numpy as np
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import FunctionTransformer
            X = np.random.RandomState(0).rand(60, 3)
            y = [0, 1] * 30
            FunctionTransformer(lambda a: a * 2).fit_transform(X)
            LogisticRegression().fit(X, y)
            print("ok")
            """
        ),
        encoding="utf-8",
    )

    trace = LocalTraceRunner(total_timeout=120).run(script)

    assert trace.ok and trace.capture is not None
    try:
        by_kind = {(i.kind, i.error is None) for i in trace.capture.items if i.kind == "estimator"}
        assert by_kind == {("estimator", True), ("estimator", False)}
        failed = next(i for i in trace.capture.items if i.error)
        assert "not picklable" in failed.error  # type: ignore[operator]
    finally:
        trace.discard_artifacts()


def test_a_notebook_whose_last_cell_fails_still_leaves_a_capture(tmp_path: Path) -> None:
    nb = nbformat.v4.new_notebook()
    nb.cells = [
        nbformat.v4.new_code_cell(DEMO),
        nbformat.v4.new_code_cell("raise RuntimeError('late failure')"),
    ]
    path = tmp_path / "late.ipynb"
    nbformat.write(nb, str(path))
    out = tmp_path / "trace.jsonl"

    result = run_notebook(path, out, cell_timeout=60, total_timeout=120)

    assert not result.ok
    assert (tmp_path / "capture_index.json").exists()
    assert (tmp_path / "capture.pkl").exists()


def test_a_hostile_index_is_ignored_not_trusted(tmp_path: Path) -> None:
    from app.audit.trace.model import MAX_INDEX_BYTES, load_capture_index

    index = tmp_path / "capture_index.json"
    index.write_text('{"version": 1, "items": [{"key": "x", "kind": "exec", "seq": 0}]}')
    assert load_capture_index(tmp_path) is None  # `kind` outside the allow-list

    index.write_text(" " * (MAX_INDEX_BYTES + 1))
    assert load_capture_index(tmp_path) is None

    index.write_text("not json")
    assert load_capture_index(tmp_path) is None
    assert load_capture_index(tmp_path / "absent") is None
