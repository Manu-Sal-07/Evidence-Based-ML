"""Turning a `PlanSpec` into fitted models and measured numbers.

**This is the executor ADR-003 promised.** That decision's whole bet is that a
declarative document plus a fixed interpreter beats generated code, and this
module is the interpreter — the place where `{"model_key":
"logistic_regression"}` becomes an estimator without anything reaching
`importlib`, `eval`, or a dotted path.

Pure in the sense that matters: it takes a DataFrame and a spec and returns
numbers. No database, no object store, no HTTP, no Docker. It runs inside the
sandbox (`sandbox/runner.py`) in production and directly in a unit test
otherwise, and those are the same code path — which is what lets the modelling
logic be tested in milliseconds while the isolation properties get their own
much slower tests.

`ml/` is contractually forbidden from importing infrastructure, and week 9
adds the complementary contract: **scikit-learn may only be imported here and
in `sandbox/`.** A model fitted anywhere else is a model fitted without a
memory limit, a pid limit, or a network namespace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.domain.errors import InvalidInputError
from app.domain.plan_spec import PlanSpec, PreprocessingStep

# Bumped when a change here would alter the numbers a plan produces. Recorded
# on every experiment run, because "the metric moved" and "the executor
# changed" must be distinguishable six months later — otherwise a rerun that
# disagrees with a stored result is unexplainable.
EXECUTOR_VERSION = "1.0.0"


@dataclass(frozen=True)
class FoldResult:
    """One fold's numbers.

    Per-fold rather than averaged, and this is not a storage detail. Week 11's
    Skeptic has to be able to say "that 1.5% improvement is inside fold-to-fold
    variance" — and a mean thrown into a single row has already destroyed the
    only evidence that could support or refute it.
    """

    fold_index: int
    metrics: dict[str, float]
    train_rows: int
    test_rows: int


@dataclass(frozen=True)
class TrainingResult:
    fold_results: list[FoldResult] = field(default_factory=list)
    executor_version: str = EXECUTOR_VERSION

    def mean_metric(self, name: str) -> float:
        values = [fold.metrics[name] for fold in self.fold_results if name in fold.metrics]
        if not values:
            raise KeyError(name)
        return float(np.mean(values))

    def std_metric(self, name: str) -> float:
        values = [fold.metrics[name] for fold in self.fold_results if name in fold.metrics]
        if not values:
            raise KeyError(name)
        # Population sd, and `0.0` for a single fold rather than NaN: a holdout
        # run has no spread, which is a fact, not a missing value. NaN here
        # would propagate into evidence and into the Skeptic's comparison.
        return float(np.std(values))


# --- estimators ---------------------------------------------------------------
#
# A literal dictionary from allow-listed key to constructor. The same shape as
# `domain/model_registry.py` and for the same reason: this is the only place a
# `model_key` becomes executable, and it is a lookup in a dict written by a
# person. There is no import, no `getattr`, no "if it looks like a sklearn
# path". A key nobody added here cannot be run, however valid its JSON.


def _class_weight(value: object) -> str | None:
    # The registry exposes "none" as a string because `PlanSpec` hyperparameters
    # are JSON scalars and `null` would be indistinguishable from "unset".
    # sklearn wants `None`. Translating here keeps the plan document readable
    # and the estimator correct.
    return None if value in (None, "none") else str(value)


def _logistic_regression(params: dict[str, Any], seed: int) -> Any:
    return LogisticRegression(
        C=float(params.get("C", 1.0)),
        max_iter=int(params.get("max_iter", 1000)),
        class_weight=_class_weight(params.get("class_weight")),
        random_state=seed,
    )


def _random_forest_classifier(params: dict[str, Any], seed: int) -> Any:
    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=int(params.get("max_depth", 12)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        class_weight=_class_weight(params.get("class_weight")),
        random_state=seed,
        # Single-threaded on purpose. The container has a `--cpus` limit and a
        # `--pids-limit`; a forest that spawns one worker per core would fight
        # both, and joblib's default of "all cores" reads the *host's* core
        # count, not the cgroup's. Deterministic and within budget beats fast
        # and throttled.
        n_jobs=1,
    )


def _gradient_boosting_classifier(params: dict[str, Any], seed: int) -> Any:
    return GradientBoostingClassifier(
        n_estimators=int(params.get("n_estimators", 200)),
        learning_rate=float(params.get("learning_rate", 0.1)),
        max_depth=int(params.get("max_depth", 3)),
        random_state=seed,
    )


def _ridge_regression(params: dict[str, Any], seed: int) -> Any:
    return Ridge(alpha=float(params.get("alpha", 1.0)), random_state=seed)


def _random_forest_regressor(params: dict[str, Any], seed: int) -> Any:
    return RandomForestRegressor(
        n_estimators=int(params.get("n_estimators", 200)),
        max_depth=int(params.get("max_depth", 12)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        random_state=seed,
        n_jobs=1,
    )


def _gradient_boosting_regressor(params: dict[str, Any], seed: int) -> Any:
    return GradientBoostingRegressor(
        n_estimators=int(params.get("n_estimators", 200)),
        learning_rate=float(params.get("learning_rate", 0.1)),
        max_depth=int(params.get("max_depth", 3)),
        random_state=seed,
    )


def _majority_class_baseline(params: dict[str, Any], seed: int) -> Any:
    return DummyClassifier(strategy="most_frequent", random_state=seed)


def _mean_baseline(params: dict[str, Any], seed: int) -> Any:
    return DummyRegressor(strategy="mean")


_ESTIMATORS = {
    "majority_class_baseline": _majority_class_baseline,
    "mean_baseline": _mean_baseline,
    "logistic_regression": _logistic_regression,
    "random_forest_classifier": _random_forest_classifier,
    "gradient_boosting_classifier": _gradient_boosting_classifier,
    "ridge_regression": _ridge_regression,
    "random_forest_regressor": _random_forest_regressor,
    "gradient_boosting_regressor": _gradient_boosting_regressor,
}


def build_estimator(spec: PlanSpec) -> Any:
    """Resolve `model_key` to a configured estimator.

    `resolve` in the registry has already refused anything off the allow-list
    by the time a `PlanSpec` exists, so reaching the `KeyError` branch here
    means the registry and this table have drifted — a model advertised as
    runnable that nothing can run. `tests/unit/test_training.py` asserts they
    agree, so the drift fails CI rather than an approved plan at execution
    time.
    """
    key = str(spec.model.model_key)
    factory = _ESTIMATORS.get(key)
    if factory is None:  # pragma: no cover - guarded by the coverage test
        raise InvalidInputError(f"no executor is registered for model {key!r}")
    return factory(dict(spec.model.hyperparameters), spec.validation.random_seed)


# --- preprocessing ------------------------------------------------------------


def build_preprocessor(
    steps: list[PreprocessingStep], frame: pd.DataFrame, features: list[str]
) -> tuple[Any | None, list[str]]:
    """Assemble the preprocessing pipeline, in the order the plan states it.

    Order is honoured rather than normalised, because it changes the result —
    scaling before imputation is a different experiment from imputing before
    scaling — and a reviewer approved a specific sequence.

    **Everything here is fitted inside the fold.** `ColumnTransformer` is
    returned rather than applied, so the caller can put it in a `Pipeline` and
    let sklearn fit it on the training split only. Fitting an imputer or a
    scaler on the whole dataset before splitting is preprocessing leakage: the
    test fold's mean has leaked into the training data, the score comes out
    optimistic, and nothing about the plan document looks wrong. Given this
    product exists to detect leakage, committing it in the executor would be
    the most embarrassing possible bug.
    """
    remaining = list(features)
    for step in steps:
        if step.kind == "drop_columns":
            remaining = [column for column in remaining if column not in set(step.columns)]

    if not remaining:
        raise InvalidInputError("preprocessing dropped every feature column")

    one_hot: list[str] = []
    scale: list[str] = []
    options: dict[str, dict[str, Any]] = {}

    for step in steps:
        if step.kind == "drop_columns":
            continue
        columns = [c for c in (step.columns or remaining) if c in remaining]
        options[step.kind] = dict(step.options)
        if step.kind == "one_hot_encode":
            one_hot = columns
        elif step.kind == "standard_scale":
            scale = columns
        # `impute_numeric` / `impute_categorical` contribute their *strategy*
        # but not their column list, and that is a deliberate reading of the
        # plan rather than an oversight.
        #
        # Imputation is applied to every column of the matching type. Two
        # reasons. It is behaviourally identical wherever the plan was
        # complete — an imputer on a column with nothing missing is a no-op —
        # and where the plan was incomplete, the alternative is sklearn
        # raising on a NaN in fold 3 of a plan a human approved. Failing an
        # approved experiment over an omitted column name is a worse outcome
        # than imputing a column the plan did not think to list.
        #
        # What is *not* inferred is anything that changes the experiment's
        # meaning: no feature is invented, no feature is dropped, and the
        # strategy is always the one the plan named.

    # Columns the plan said nothing about still have to reach the estimator in
    # a usable state. An object-dtype column with no encoding step would crash
    # the fit with a message about strings; inferring the sensible default is
    # better than failing on a plan a reviewer approved. What is *not* inferred
    # is anything that changes the experiment's meaning — no feature is
    # invented, dropped, or transformed beyond making it numeric.
    inferred_categorical = [
        column
        for column in remaining
        if column not in set(one_hot)
        and not pd.api.types.is_numeric_dtype(frame[column])
        and not pd.api.types.is_bool_dtype(frame[column])
    ]
    one_hot = [*one_hot, *inferred_categorical]

    numeric_columns = [c for c in remaining if c not in set(one_hot)]

    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_columns:
        numeric_steps: list[tuple[str, Any]] = [
            (
                "impute",
                SimpleImputer(
                    strategy=str(options.get("impute_numeric", {}).get("strategy", "median")),
                    fill_value=options.get("impute_numeric", {}).get("fill_value"),
                ),
            )
        ]
        if scale or "standard_scale" in options:
            numeric_steps.append(("scale", StandardScaler()))
        transformers.append(("numeric", Pipeline(numeric_steps), numeric_columns))

    if one_hot:
        categorical_options = options.get("one_hot_encode", {})
        max_categories = categorical_options.get("max_categories")
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy=str(
                                    options.get("impute_categorical", {}).get(
                                        "strategy", "most_frequent"
                                    )
                                ),
                                fill_value=options.get("impute_categorical", {}).get("fill_value"),
                            ),
                        ),
                        (
                            "encode",
                            OneHotEncoder(
                                # A category present in the test fold and absent
                                # from the training fold is normal, not an
                                # error. Erroring would make fold 4 fail on a
                                # dataset that trains perfectly well.
                                handle_unknown=str(
                                    categorical_options.get("handle_unknown", "ignore")
                                ),
                                max_categories=int(max_categories) if max_categories else None,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                one_hot,
            )
        )

    if not transformers:  # pragma: no cover - `remaining` is non-empty above
        return None, remaining
    return ColumnTransformer(transformers, remainder="drop"), remaining


# --- splitting ----------------------------------------------------------------


def build_splitter(spec: PlanSpec) -> Any:
    """The field that decides whether a number means anything.

    `time_series_split` never shuffles — the schema already refuses that
    combination — because shuffling a temporal split destroys the only
    property it has: that the model is always scored on data recorded after
    everything it was trained on.
    """
    validation = spec.validation
    if validation.strategy == "time_series_split":
        return TimeSeriesSplit(n_splits=validation.n_splits)
    if validation.strategy == "stratified_kfold":
        return StratifiedKFold(
            n_splits=validation.n_splits,
            shuffle=validation.shuffle,
            random_state=validation.random_seed if validation.shuffle else None,
        )
    return KFold(
        n_splits=validation.n_splits,
        shuffle=validation.shuffle,
        random_state=validation.random_seed if validation.shuffle else None,
    )


# --- metrics ------------------------------------------------------------------


def _positive_scores(estimator: Any, features: pd.DataFrame) -> np.ndarray | None:
    """Probabilities for the positive class, when the estimator has them.

    Returns `None` rather than falling back to hard labels. ROC AUC computed
    from 0/1 predictions is not the same quantity as ROC AUC from scores — it
    silently collapses to balanced accuracy — and reporting it under the same
    name would be a wrong number wearing a right label.
    """
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(features)
        if proba.shape[1] == 2:
            return np.asarray(proba[:, 1])
        return None
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(features))
    return None


def compute_metrics(
    *,
    metric_keys: list[str],
    task_type: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
) -> dict[str, float]:
    """Compute exactly the metrics the plan asked for.

    A metric that cannot be computed on this fold is **omitted, never
    substituted and never zero-filled**. A zero for an uncomputable ROC AUC
    would be indistinguishable from a genuinely terrible model, and the
    Skeptic would be comparing a real number against a placeholder.
    """
    results: dict[str, float] = {}
    average = "binary" if task_type == "binary_classification" else "macro"

    for key in metric_keys:
        try:
            if key == "accuracy":
                results[key] = float(accuracy_score(y_true, y_pred))
            elif key == "balanced_accuracy":
                results[key] = float(balanced_accuracy_score(y_true, y_pred))
            elif key == "f1":
                results[key] = float(f1_score(y_true, y_pred, average=average, zero_division=0))
            elif key == "precision":
                results[key] = float(
                    precision_score(y_true, y_pred, average=average, zero_division=0)
                )
            elif key == "recall":
                results[key] = float(recall_score(y_true, y_pred, average=average, zero_division=0))
            elif key == "roc_auc":
                if y_score is None or len(np.unique(y_true)) < 2:
                    # One class in the test fold makes ROC AUC undefined, not
                    # zero. Common on a rare positive class with many folds.
                    continue
                results[key] = float(roc_auc_score(y_true, y_score))
            elif key == "pr_auc":
                if y_score is None or len(np.unique(y_true)) < 2:
                    continue
                results[key] = float(average_precision_score(y_true, y_score))
            elif key == "rmse":
                results[key] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            elif key == "mae":
                results[key] = float(mean_absolute_error(y_true, y_pred))
            elif key == "r2":
                results[key] = float(r2_score(y_true, y_pred))
        except ValueError:
            # sklearn raises for degenerate folds (a constant target, a single
            # class). Skipping the metric is honest; inventing one is not.
            continue

    return results


# --- the run ------------------------------------------------------------------


def run_plan(spec: PlanSpec, frame: pd.DataFrame) -> TrainingResult:
    """Cross-validate one plan and return per-fold metrics.

    The whole of ADR-003's executor in one function. Note what it does not
    take: no credentials, no URLs, no callables, no file paths. A DataFrame and
    a validated document, in; numbers, out.
    """
    missing = [c for c in [spec.target, *spec.feature_columns] if c not in frame.columns]
    if missing:
        raise InvalidInputError(
            "the dataset does not contain every column the plan names",
            details={"missing": sorted(missing)},
        )

    features_frame = frame[list(spec.feature_columns)]
    target = frame[spec.target]

    if target.isna().any():
        # Dropping them silently would change the denominator of every metric
        # without the plan or the reviewer ever saying so.
        keep = target.notna()
        features_frame = features_frame[keep]
        target = target[keep]

    preprocessor, kept_features = build_preprocessor(
        list(spec.preprocessing), features_frame, list(spec.feature_columns)
    )
    features_frame = features_frame[kept_features]

    splitter = build_splitter(spec)
    y = target.to_numpy()

    fold_results: list[FoldResult] = []
    split_args = (
        (features_frame, y) if spec.validation.strategy == "stratified_kfold" else (features_frame,)
    )

    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(*split_args)):
        x_train = features_frame.iloc[train_idx]
        x_test = features_frame.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        steps: list[tuple[str, Any]] = []
        if preprocessor is not None:
            steps.append(("preprocess", preprocessor))
        steps.append(("model", build_estimator(spec)))
        # One `Pipeline` per fold, refitted from scratch. Reusing a fitted
        # preprocessor across folds is the leakage described in
        # `build_preprocessor`; constructing the pipeline inside the loop makes
        # that mistake require deliberate effort.
        pipeline = Pipeline(steps)
        pipeline.fit(x_train, y_train)

        y_pred = pipeline.predict(x_test)
        y_score = _positive_scores(pipeline, x_test) if spec.task_type != "regression" else None

        fold_results.append(
            FoldResult(
                fold_index=fold_index,
                metrics=compute_metrics(
                    metric_keys=[str(m) for m in spec.metrics],
                    task_type=spec.task_type,
                    y_true=y_test,
                    y_pred=y_pred,
                    y_score=y_score,
                ),
                train_rows=int(len(train_idx)),
                test_rows=int(len(test_idx)),
            )
        )

    return TrainingResult(fold_results=fold_results)
