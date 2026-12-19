"""Structural checks (week 2): what the order of calls in a trace says.

The six golden fixtures are the contract: each planted code-level bug yields
its hypothesis, and the clean notebook, and the fixtures whose bug is not
structural, yield none. A false hypothesis on the clean fixture is the failure
that would make the tool useless, so it is asserted explicitly.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.audit.inspect.structural import structural_hypotheses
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


def _script_from_notebook(name: str, dest: Path) -> Path:
    nb = json.loads((FIXTURES / f"{name}.ipynb").read_text(encoding="utf-8"))
    dest.write_text(
        "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"),
        encoding="utf-8",
    )
    return dest


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, PipelineTrace]]:
    work = tmp_path_factory.mktemp("structural")
    runner = LocalTraceRunner(total_timeout=600)
    out = {n: runner.run(_script_from_notebook(n, work / f"{n}.py")) for n in NAMES}
    yield out
    for trace in out.values():
        trace.discard_artifacts()


def _kinds(trace: PipelineTrace) -> list[str]:
    return [h.kind for h in structural_hypotheses(trace)]


def test_fit_before_split_is_found_with_both_steps_traced_into_the_split(traces) -> None:
    found = {h.kind: h for h in structural_hypotheses(traces["fit_before_split"])}

    fit = found["FIT_BEFORE_SPLIT"]
    assert fit.detail["steps"] == ["StandardScaler", "SelectKBest"]
    assert fit.detail["rows"] == 300 and fit.detail["uses_target"] is True
    assert fit.lineage == "fingerprint"
    assert fit.intervention == "MOVE_TRANSFORMERS_INTO_FOLDS"
    assert found["SELECTION_BEFORE_SPLIT"].detail["steps"] == ["SelectKBest"]


def test_resampling_before_the_split_is_found_and_says_how_many_rows_it_added(traces) -> None:
    [found] = structural_hypotheses(traces["smote_before_split"])

    assert found.kind == "RESAMPLE_BEFORE_SPLIT"
    assert found.intervention == "MOVE_RESAMPLING_INTO_FOLDS"
    assert found.detail["samplers"] == ["SMOTE"]
    assert found.detail["rows_after"] > found.detail["rows_before"]
    assert found.lineage == "fingerprint"


@pytest.mark.parametrize("name", ["clean", "entity_overlap", "time_leak", "post_outcome_column"])
def test_no_structural_hypothesis_where_the_code_is_structurally_fine(name, traces) -> None:
    """The clean notebook especially: its scaler is inside a pipeline handed to
    `cross_val_score`, so nothing is fitted before the split. The other three
    have data-level bugs, which structural checks must not claim to see."""
    assert _kinds(traces[name]) == []


def _trace(tmp_path: Path, code: str) -> PipelineTrace:
    script = tmp_path / "s.py"
    script.write_text(textwrap.dedent(code), encoding="utf-8")
    trace = LocalTraceRunner(total_timeout=300).run(script)
    assert trace.ok, trace.error
    return trace


def test_a_scaler_fitted_on_unrelated_data_is_not_blamed(tmp_path: Path) -> None:
    """Lineage matters: this scaler sees all 200 rows of *other* data, and the
    split uses different data. Same row count, no fingerprint link."""
    trace = _trace(
        tmp_path,
        """
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        rng = np.random.RandomState(0)
        other = rng.rand(200, 3)
        StandardScaler().fit_transform(other)
        X, y = rng.rand(200, 3), rng.randint(0, 2, 200)
        Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
        LogisticRegression().fit(Xtr, ytr)
        """,
    )
    found = structural_hypotheses(trace)

    # It is still reported (a scaler did see every row before the split) but
    # honestly marked as weak: only the row count matched.
    assert [h.lineage for h in found if h.kind == "FIT_BEFORE_SPLIT"] == ["row-count"]


def test_a_transformer_fitted_after_the_split_on_train_only_is_fine(tmp_path: Path) -> None:
    trace = _trace(
        tmp_path,
        """
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        rng = np.random.RandomState(0)
        X, y = rng.rand(200, 3), rng.randint(0, 2, 200)
        Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
        scaler = StandardScaler().fit(Xtr)
        LogisticRegression().fit(scaler.transform(Xtr), ytr)
        """,
    )
    assert structural_hypotheses(trace) == []


def test_a_search_fitted_on_the_test_partition_is_found(tmp_path: Path) -> None:
    trace = _trace(
        tmp_path,
        """
        import numpy as np
        from sklearn.model_selection import GridSearchCV, train_test_split
        from sklearn.linear_model import LogisticRegression
        rng = np.random.RandomState(0)
        X, y = rng.rand(300, 4), rng.randint(0, 2, 300)
        Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
        grid = GridSearchCV(LogisticRegression(), {"C": [0.1, 1, 10]}, cv=3)
        grid.fit(Xte, yte)
        print("score", round(grid.best_score_, 4))
        """,
    )
    [found] = structural_hypotheses(trace)

    assert found.kind == "SEARCH_SCORED_ON_TEST"
    assert found.intervention == "NESTED_CV"
    assert found.detail["on_test_partition"] is True


def test_reporting_the_searchs_own_best_score_is_found(tmp_path: Path) -> None:
    trace = _trace(
        tmp_path,
        """
        import numpy as np
        from sklearn.model_selection import GridSearchCV
        from sklearn.linear_model import LogisticRegression
        rng = np.random.RandomState(0)
        X, y = rng.rand(300, 4), rng.randint(0, 2, 300)
        grid = GridSearchCV(LogisticRegression(), {"C": [0.1, 1, 10]}, cv=3)
        grid.fit(X, y)
        print(f"best CV score: {grid.best_score_:.6f}")
        """,
    )
    assert trace.claimed_score is not None and trace.claimed_score.metric == "search:best_score_"
    [found] = structural_hypotheses(trace)

    assert found.detail == {
        "search": "GridSearchCV",
        "on_test_partition": False,
        "reported_best": True,
    }


def test_a_properly_nested_search_is_not_flagged(tmp_path: Path) -> None:
    """The search is fitted on the training partition and the score is a
    separate held-out measurement, which is the correct pattern."""
    trace = _trace(
        tmp_path,
        """
        import numpy as np
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import GridSearchCV, train_test_split
        from sklearn.linear_model import LogisticRegression
        rng = np.random.RandomState(0)
        X, y = rng.rand(300, 4), rng.randint(0, 2, 300)
        Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
        grid = GridSearchCV(LogisticRegression(), {"C": [0.1, 1, 10]}, cv=3).fit(Xtr, ytr)
        print(f"test AUC: {roc_auc_score(yte, grid.predict_proba(Xte)[:, 1]):.6f}")
        """,
    )
    assert structural_hypotheses(trace) == []


_TRANSFORM_THEN_OVERSAMPLE = """
    import numpy as np
    from imblearn.over_sampling import RandomOverSampler
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    rng = np.random.RandomState(0)
    X, y = rng.rand(200, 3), (rng.rand(200) < 0.15).astype(int)
    {scale}
    Xs, ys = RandomOverSampler(random_state=0).fit_resample(Xp, y)
    Xtr, Xte, ytr, yte = train_test_split(Xs, ys, random_state=0)
    m = LogisticRegression().fit(Xtr, ytr)
    print("Accuracy:", accuracy_score(yte, m.predict(Xte)))
    """


def test_a_transformer_on_every_row_before_an_oversampler_is_found(tmp_path: Path) -> None:
    """The oversampler changes the row count, so the scaler saw 200 rows and the split saw more.
    Comparing with the split's row count alone once dropped the scaler without a word, on a real
    notebook whose ColumnTransformer was fitted on every row before RandomOverSampler."""
    from app.audit.reconstruct.plan import build_plan

    trace = _trace(
        tmp_path, _TRANSFORM_THEN_OVERSAMPLE.format(scale="Xp = StandardScaler().fit_transform(X)")
    )
    found = {h.kind: h for h in structural_hypotheses(trace)}

    fit = found["FIT_BEFORE_SPLIT"]
    assert fit.detail["steps"] == ["StandardScaler"]
    assert fit.detail["rows"] == 200  # the rows it saw, not the oversampled count
    assert fit.lineage == "fingerprint"
    assert "RESAMPLE_BEFORE_SPLIT" in found
    plan = build_plan(trace.events, trace.claimed_score)
    calls = {e["seq"]: e.get("cls") for e in trace.events}
    assert [calls[s] for s in plan.pre_split_seqs] == ["StandardScaler", "RandomOverSampler"]


def test_a_transformer_on_some_rows_before_an_oversampler_is_still_not_all_rows(
    tmp_path: Path,
) -> None:
    """Widening "every row" to include the oversampler's input must not widen it further: a
    scaler fitted on 150 of the 200 rows matches neither count."""
    trace = _trace(
        tmp_path,
        _TRANSFORM_THEN_OVERSAMPLE.format(scale="StandardScaler().fit_transform(X[:150]); Xp = X"),
    )

    assert "FIT_BEFORE_SPLIT" not in {h.kind for h in structural_hypotheses(trace)}
