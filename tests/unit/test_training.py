"""The executor's modelling decisions, tested without Docker.

`ml/training.py` is pure — a DataFrame and a `PlanSpec` in, numbers out — and
these tests run in milliseconds because of it. That separation is the whole
argument for the module boundary: the isolation properties are slow to test
and need a container, while "does this preprocess inside the fold" is fast and
needs nothing.

The most important test in this file is
`test_preprocessing_is_fitted_inside_the_fold_not_on_the_whole_dataset`.
Getting that wrong would mean this product commits, in its own executor,
exactly the leakage it exists to detect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.domain.errors import InvalidInputError
from app.domain.model_registry import MODEL_KEYS, baselines_for_task
from app.domain.plan_spec import PlanSpec
from app.ml.training import (
    _ESTIMATORS,
    build_estimator,
    build_preprocessor,
    build_splitter,
    compute_metrics,
    run_plan,
)


def _frame(n: int = 200, *, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "tenure": rng.integers(0, 60, n),
            "charges": rng.normal(50, 15, n),
            "plan_type": rng.choice(["a", "b", "c"], n),
        }
    )
    signal = 0.06 * frame["tenure"] - 0.04 * frame["charges"] + rng.normal(0, 1, n)
    frame["churn"] = (signal > signal.median()).astype(int)
    frame["amount"] = rng.normal(100, 20, n)
    return frame


def _spec(**overrides: object) -> PlanSpec:
    base: dict[str, object] = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": ["tenure", "charges", "plan_type"],
        "model": {"model_key": "logistic_regression"},
        "validation": {"strategy": "stratified_kfold", "n_splits": 5},
        "metrics": ["pr_auc", "roc_auc"],
        "primary_metric": "pr_auc",
    }
    base.update(overrides)
    return PlanSpec.model_validate(base)


# --- the allow-list, end to end -----------------------------------------------


def test_every_allow_listed_model_has_an_executor() -> None:
    """A model the schema accepts and nothing can run is a broken promise.

    `domain/model_registry.py` is what plan validation checks against, and
    `_ESTIMATORS` here is what actually constructs the thing. Two lists that
    must agree eventually will not, and the failure mode is the worst
    available: it surfaces at execution time, after a human has approved a
    plan, on an investigation that has already cost two LLM calls.
    """
    assert set(MODEL_KEYS) == set(_ESTIMATORS)


def test_a_model_key_never_reaches_a_dynamic_import() -> None:
    """ADR-003's central consequence, asserted against the AST.

    The registry is a literal dict and so is `_ESTIMATORS`. Nothing in the
    resolution chain imports by name, so a `model_key` an LLM invented cannot
    become code even if it somehow passed the schema.

    Checked by parsing rather than by grepping the source. The first version
    of this test searched the text for "importlib" and failed immediately —
    on the docstrings that *say* importlib is never used. A test that cannot
    tell a comment from a call is a test that will be silenced rather than
    fixed, and a silenced test on this property is worse than none.
    """
    import ast
    import inspect

    from app.domain import model_registry
    from app.ml import training

    forbidden_calls = {"eval", "exec", "compile", "__import__"}
    forbidden_modules = {"importlib"}

    for module in (training, model_registry):
        tree = ast.parse(inspect.getsource(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"{module.__name__} calls {node.func.id}()"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules, (
                        f"{module.__name__} imports {alias.name}"
                    )
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_modules, (
                    f"{module.__name__} imports from {node.module}"
                )


@pytest.mark.parametrize("model_key", sorted(_ESTIMATORS))
def test_every_estimator_constructs_with_registry_defaults(model_key: str) -> None:
    task = (
        "regression"
        if model_key in {"mean_baseline", "ridge_regression"} or "regressor" in model_key
        else "binary_classification"
    )
    spec = _spec(
        task_type=task,
        target="amount" if task == "regression" else "churn",
        feature_columns=["tenure", "charges"],
        model={"model_key": model_key},
        validation={"strategy": "kfold", "n_splits": 3},
        metrics=["r2"] if task == "regression" else ["roc_auc"],
        primary_metric="r2" if task == "regression" else "roc_auc",
        is_baseline=model_key in {m.key for m in baselines_for_task(task)},
    )
    assert build_estimator(spec) is not None


# --- leakage in our own executor ----------------------------------------------


def test_preprocessing_is_fitted_inside_the_fold_not_on_the_whole_dataset() -> None:
    """The bug that would embarrass this project most, guarded directly.

    If a scaler or an imputer is fitted before splitting, the test fold's mean
    has leaked into the training data. The score comes out optimistic, every
    fold agrees with every other, and nothing about the plan document looks
    wrong — which is exactly the failure mode the whole product exists to
    catch. Committing it in our own executor would be indefensible.

    `build_preprocessor` returns an *unfitted* transformer for the caller to
    put in a `Pipeline`, and `run_plan` constructs that pipeline inside the
    fold loop. This asserts the first half: nothing comes back fitted.
    """
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    frame = _frame()
    spec = _spec(
        preprocessing=[
            {"kind": "standard_scale", "columns": ["tenure", "charges"]},
            {"kind": "impute_numeric", "columns": ["tenure"], "options": {"strategy": "mean"}},
        ]
    )
    preprocessor, _ = build_preprocessor(
        list(spec.preprocessing), frame[list(spec.feature_columns)], list(spec.feature_columns)
    )

    assert preprocessor is not None
    with pytest.raises(NotFittedError):
        check_is_fitted(preprocessor)


def test_a_fresh_pipeline_is_built_for_every_fold() -> None:
    """The second half: the fold loop must not reuse a fitted preprocessor.

    Asserted behaviourally. If one scaler were fitted once and reused, the
    folds would share state and the run would still produce five results —
    silently wrong rather than obviously broken. Instead this checks the
    property that state-sharing would violate: the numbers differ per fold,
    because each fold really did see different training data.
    """
    spec = _spec(preprocessing=[{"kind": "standard_scale", "columns": ["tenure"]}])
    result = run_plan(spec, _frame())
    aucs = [fold.metrics["roc_auc"] for fold in result.fold_results]
    assert len(set(aucs)) > 1, "identical scores across folds suggests shared fitted state"


# --- splitting ----------------------------------------------------------------


def test_a_time_series_split_never_trains_on_the_future() -> None:
    """The field that decides whether a number means anything.

    Random K-Fold on temporal data trains on the future and scores itself on
    the past, and the number it produces looks excellent. This asserts the
    property directly: every training index precedes every test index.
    """
    spec = _spec(
        validation={"strategy": "time_series_split", "n_splits": 4, "shuffle": False},
    )
    splitter = build_splitter(spec)
    frame = _frame()
    for train_idx, test_idx in splitter.split(frame):
        assert max(train_idx) < min(test_idx)


def test_a_time_series_split_cannot_be_asked_to_shuffle() -> None:
    """Refused by the schema, before the executor ever sees it."""
    with pytest.raises(ValueError, match="cannot shuffle"):
        _spec(validation={"strategy": "time_series_split", "n_splits": 3, "shuffle": True})


def test_the_same_seed_produces_the_same_numbers() -> None:
    """The reproducibility claim the evidence model rests on.

    Same spec, same bytes, same numbers. Without it, "rerun the experiment"
    could not distinguish a genuine change from ordinary randomness, and every
    stored metric would be unfalsifiable.
    """
    frame = _frame()
    first = run_plan(_spec(), frame)
    second = run_plan(_spec(), frame)
    assert [f.metrics for f in first.fold_results] == [f.metrics for f in second.fold_results]


# --- metrics ------------------------------------------------------------------


def test_a_metric_that_cannot_be_computed_is_omitted_not_zero_filled() -> None:
    """Zero and undefined are different facts.

    A fold whose test split contains one class makes ROC AUC undefined — a
    real situation on a rare positive class. Storing `0.0` for it would be
    indistinguishable from a model that ranks perfectly backwards, and week
    11's Skeptic would compare a real number against a placeholder.
    """
    metrics = compute_metrics(
        metric_keys=["roc_auc", "accuracy"],
        task_type="binary_classification",
        y_true=np.zeros(10, dtype=int),
        y_pred=np.zeros(10, dtype=int),
        y_score=np.linspace(0, 1, 10),
    )
    assert "roc_auc" not in metrics
    assert metrics["accuracy"] == 1.0


def test_only_the_metrics_the_plan_asked_for_are_computed() -> None:
    """The plan is the contract; the executor does not volunteer extras."""
    metrics = compute_metrics(
        metric_keys=["accuracy"],
        task_type="binary_classification",
        y_true=np.array([0, 1, 0, 1]),
        y_pred=np.array([0, 1, 1, 1]),
        y_score=np.array([0.1, 0.9, 0.8, 0.7]),
    )
    assert set(metrics) == {"accuracy"}


def test_roc_auc_is_computed_from_scores_not_from_hard_labels() -> None:
    """Silently degrading it would report a different quantity under one name.

    ROC AUC from 0/1 predictions collapses to balanced accuracy. With real
    scores it is a ranking measure. A model whose ranking is good but whose
    threshold is bad scores very differently under the two, so falling back
    would understate exactly the models this system is meant to surface.
    """
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 0])  # everything below the threshold
    y_score = np.array([0.1, 0.2, 0.8, 0.9])  # but ranked perfectly

    with_scores = compute_metrics(
        metric_keys=["roc_auc"],
        task_type="binary_classification",
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
    )
    without = compute_metrics(
        metric_keys=["roc_auc"],
        task_type="binary_classification",
        y_true=y_true,
        y_pred=y_pred,
        y_score=None,
    )
    assert with_scores["roc_auc"] == 1.0
    assert "roc_auc" not in without


# --- baselines ----------------------------------------------------------------


def test_the_majority_baseline_cannot_rank_and_says_so() -> None:
    """Why a baseline is run at all, as a number.

    `majority_class_baseline` always predicts the most frequent class, so its
    ROC AUC is 0.5 by construction — it has no ordering to offer. On an
    imbalanced target its *accuracy* would be excellent, which is the exact
    illusion the registry's note describes and the reason the baseline must
    be run rather than assumed.
    """
    result = run_plan(
        _spec(model={"model_key": "majority_class_baseline"}, is_baseline=True), _frame()
    )
    assert all(fold.metrics["roc_auc"] == pytest.approx(0.5) for fold in result.fold_results)


def test_a_real_model_beats_the_baseline_on_a_learnable_signal() -> None:
    """A sanity check on the executor itself, not on the model.

    If this failed, the pipeline would be mis-wiring features or targets: the
    planted signal in `_frame` is linear and strong, so logistic regression
    must separate it. It is the cheapest possible guard against "the executor
    trained on noise and nobody noticed".
    """
    frame = _frame()
    baseline = run_plan(
        _spec(model={"model_key": "majority_class_baseline"}, is_baseline=True), frame
    )
    candidate = run_plan(_spec(), frame)
    assert candidate.mean_metric("roc_auc") > baseline.mean_metric("roc_auc") + 0.2


def test_variance_across_folds_is_preserved_for_the_skeptic() -> None:
    """Week 11 cannot judge an improvement without it.

    A mean stored at write time would have destroyed this. The standard
    deviation is a real number here because there are five real folds behind
    it — and `std_metric` returns `0.0` rather than NaN for a single fold,
    because "no spread" is a fact, not a missing value.
    """
    result = run_plan(_spec(), _frame())
    assert len(result.fold_results) == 5
    assert result.std_metric("roc_auc") > 0.0


# --- refusals -----------------------------------------------------------------


def test_a_plan_naming_a_column_the_dataset_lacks_is_refused() -> None:
    with pytest.raises(InvalidInputError, match="does not contain every column"):
        run_plan(_spec(feature_columns=["tenure", "no_such_column"]), _frame())


def test_dropping_every_feature_is_refused_rather_than_fitted_on_nothing() -> None:
    with pytest.raises(InvalidInputError, match="dropped every feature"):
        run_plan(
            _spec(
                preprocessing=[
                    {"kind": "drop_columns", "columns": ["tenure", "charges", "plan_type"]}
                ]
            ),
            _frame(),
        )


def test_a_categorical_column_the_plan_forgot_to_encode_still_runs() -> None:
    """An omitted encoding step must not fail a plan a human approved.

    `plan_type` is strings, and no `one_hot_encode` step names it. Erroring
    would be defensible but unhelpful: the reviewer approved a modelling
    decision, not a preprocessing oversight, and the inference changes nothing
    about the experiment's meaning — no feature is invented or dropped.
    """
    result = run_plan(_spec(preprocessing=[]), _frame())
    assert len(result.fold_results) == 5
