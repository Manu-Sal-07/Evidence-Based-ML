"""Unit tests for the PlanSpec schema and the model allow-list.

The schema is the security boundary (ADR-003), so most of these tests assert
what it **refuses**. A schema is only as good as the documents it turns away.

The coverage tests at the bottom are the ones that keep a broad schema honest:
every enum value the schema accepts must be backed by a registry entry, so the
system can never advertise a capability nothing knows about.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.domain import model_registry
from app.domain.errors import InvalidInputError
from app.domain.model_registry import (
    METRIC_KEYS,
    MODEL_KEYS,
    baselines_for_task,
    resolve,
    resolve_metric,
)
from app.domain.plan_spec import PlanSpec


def _plan(**overrides) -> dict:
    base = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": ["tenure", "charges"],
        "model": {"model_key": "logistic_regression"},
        "validation": {"strategy": "stratified_kfold"},
        "metrics": ["pr_auc", "roc_auc"],
        "primary_metric": "pr_auc",
    }
    base.update(overrides)
    return base


def test_a_well_formed_plan_parses() -> None:
    plan = PlanSpec.model_validate(_plan())

    assert plan.model.model_key == "logistic_regression"
    assert plan.summary()["validation"] == "stratified_kfold(n_splits=5)"


# --- the allow-list -----------------------------------------------------------


def test_an_unknown_model_key_is_rejected() -> None:
    """The closed list is what keeps ADR-003's promise."""
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(_plan(model={"model_key": "xgboost"}))


def test_a_dotted_import_path_is_rejected_as_a_model_key() -> None:
    """The specific attack ADR-003 exists to close.

    `model_key` being a Literal rather than a str means an importable path
    cannot even be represented, let alone reach `importlib`.
    """
    for hostile in (
        "sklearn.ensemble.RandomForestClassifier",
        "os.system",
        "builtins:eval",
        "../../etc/passwd",
    ):
        with pytest.raises(ValidationError):
            PlanSpec.model_validate(_plan(model={"model_key": hostile}))


def test_resolve_refuses_an_unknown_key_without_importing_anything() -> None:
    with pytest.raises(InvalidInputError, match="not on the allow-list"):
        resolve("pkg.module:Class")


def test_an_invented_field_is_rejected_rather_than_dropped() -> None:
    """`extra="forbid"` in one test.

    Silently dropping an unknown field would mean the plan a human approved
    differs from the plan the model proposed — and nobody would know.
    """
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(_plan(eval_code="import os; os.system('rm -rf /')"))


def test_unknown_hyperparameters_are_rejected() -> None:
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(
            _plan(model={"model_key": "logistic_regression", "hyperparameters": {"eval": "x"}})
        )


def test_hyperparameter_bounds_are_enforced() -> None:
    """A bound is a resource control, not just a correctness one.

    `n_estimators: 100000` is valid JSON and a denial of service; the sandbox
    would eventually kill it, but failing here costs nothing.
    """
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(
            _plan(
                model={
                    "model_key": "random_forest_classifier",
                    "hyperparameters": {"n_estimators": 100_000},
                }
            )
        )


def test_a_hyperparameter_outside_its_choices_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(
            _plan(
                model={
                    "model_key": "logistic_regression",
                    "hyperparameters": {"class_weight": "magic"},
                }
            )
        )


# --- internal consistency -----------------------------------------------------


def test_the_target_cannot_also_be_a_feature() -> None:
    """The single most damaging plan-level mistake, and trivially checkable."""
    with pytest.raises(ValidationError, match="target must not appear"):
        PlanSpec.model_validate(_plan(feature_columns=["tenure", "churn"]))


def test_the_primary_metric_must_be_reported() -> None:
    with pytest.raises(ValidationError, match="primary_metric"):
        PlanSpec.model_validate(_plan(primary_metric="f1", metrics=["roc_auc"]))


def test_a_model_must_support_the_task_type() -> None:
    with pytest.raises(ValidationError, match="does not support"):
        PlanSpec.model_validate(
            _plan(model={"model_key": "ridge_regression"})  # regression-only
        )


def test_a_metric_must_apply_to_the_task_type() -> None:
    with pytest.raises(ValidationError, match="does not apply"):
        PlanSpec.model_validate(_plan(metrics=["rmse"], primary_metric="rmse"))


def test_the_baseline_flag_must_match_the_model() -> None:
    """Stops a strong model masquerading as the floor it is meant to be beaten
    against."""
    with pytest.raises(ValidationError, match="is_baseline"):
        PlanSpec.model_validate(_plan(is_baseline=True))


def test_a_registry_baseline_parses_when_flagged() -> None:
    plan = PlanSpec.model_validate(
        _plan(model={"model_key": "majority_class_baseline"}, is_baseline=True)
    )
    assert plan.is_baseline


def test_duplicate_feature_columns_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicates"):
        PlanSpec.model_validate(_plan(feature_columns=["tenure", "tenure"]))


def test_time_series_split_cannot_shuffle() -> None:
    """Shuffling destroys the only property the strategy has."""
    with pytest.raises(ValidationError, match="cannot shuffle"):
        PlanSpec.model_validate(
            _plan(validation={"strategy": "time_series_split", "shuffle": True})
        )


def test_n_splits_is_bounded() -> None:
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(_plan(validation={"strategy": "kfold", "n_splits": 1}))
    with pytest.raises(ValidationError):
        PlanSpec.model_validate(_plan(validation={"strategy": "kfold", "n_splits": 500}))


def test_drop_columns_requires_columns() -> None:
    """Guessing what an empty step meant would be exactly the silent repair
    ADR-010 forbids."""
    with pytest.raises(ValidationError, match="drop_columns requires"):
        PlanSpec.model_validate(_plan(preprocessing=[{"kind": "drop_columns", "columns": []}]))


def test_unknown_preprocessing_options_are_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown options"):
        PlanSpec.model_validate(
            _plan(preprocessing=[{"kind": "standard_scale", "options": {"shell": "sh"}}])
        )


def test_an_invalid_imputation_strategy_is_rejected() -> None:
    with pytest.raises(ValidationError, match="impute_numeric strategy"):
        PlanSpec.model_validate(
            _plan(
                preprocessing=[
                    {
                        "kind": "impute_numeric",
                        "columns": ["charges"],
                        "options": {"strategy": "wild_guess"},
                    }
                ]
            )
        )


def test_a_plan_is_frozen_once_parsed() -> None:
    """An approved plan is an audit record; an object that can be mutated
    after approval is not one."""
    plan = PlanSpec.model_validate(_plan())
    with pytest.raises(ValidationError):
        plan.target = "something_else"  # type: ignore[misc]


def test_regression_plans_parse_end_to_end() -> None:
    """The schema covers regression as a first-class case, not an afterthought.

    `ProblemSpec` has validated three task types since week 5; a PlanSpec that
    only spoke binary classification would contradict a contract already
    shipped.
    """
    plan = PlanSpec.model_validate(
        {
            "task_type": "regression",
            "target": "revenue",
            "feature_columns": ["tenure", "charges"],
            "model": {"model_key": "gradient_boosting_regressor"},
            "validation": {"strategy": "kfold"},
            "metrics": ["rmse", "r2"],
            "primary_metric": "rmse",
        }
    )
    assert plan.task_type == "regression"


def test_multiclass_plans_parse_end_to_end() -> None:
    plan = PlanSpec.model_validate(
        _plan(
            task_type="multiclass_classification",
            metrics=["f1", "balanced_accuracy"],
            primary_metric="f1",
        )
    )
    assert plan.task_type == "multiclass_classification"


# --- coverage: a broad schema must not outrun the registry --------------------


def test_every_model_key_in_the_schema_resolves() -> None:
    """The invariant that makes a wide allow-list safe.

    Breadth was a deliberate choice — the system should feel complete for
    regression as well as classification — and this is the check that stops
    breadth becoming a set of untested paths. Week 9 extends it to assert an
    executor exists for each key.
    """
    for key in MODEL_KEYS:
        spec = resolve(key)
        assert spec.supported_tasks, f"{key} claims no task types"
        assert spec.supported_tasks <= model_registry.supported_task_types()


def test_every_metric_key_in_the_schema_resolves() -> None:
    for key in METRIC_KEYS:
        spec = resolve_metric(key)
        assert spec.supported_tasks


def test_every_task_type_has_at_least_one_model_and_one_baseline() -> None:
    """Without this, a task type could be accepted by ProblemSpec and then be
    unplannable — a capability advertised at one layer and absent at the next.
    """
    for task in sorted(model_registry.supported_task_types()):
        assert model_registry.models_for_task(task), f"no model supports {task}"
        assert baselines_for_task(task), f"no baseline exists for {task}"


def test_every_task_type_has_at_least_one_imbalance_robust_metric() -> None:
    """Plan validation rejects a fragile primary metric on skewed data, so
    every task must have something valid to fall back to."""
    for task in sorted(model_registry.supported_task_types()):
        usable = [m for m in model_registry.metrics_for_task(task) if m.robust_to_imbalance]
        assert usable, f"{task} has no imbalance-robust metric to recommend"


def test_baselines_are_marked_and_carry_no_hyperparameters() -> None:
    """A baseline with knobs is not a baseline — it is a candidate that can be
    tuned until it flatters the comparison."""
    for key in MODEL_KEYS:
        spec = resolve(key)
        if spec.is_baseline:
            assert spec.hyperparameters == ()
