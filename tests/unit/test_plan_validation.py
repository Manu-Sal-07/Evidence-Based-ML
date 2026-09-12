"""Unit tests for the deterministic `validate_plans` node.

The rule that matters most is the temporal one — `hld.md` names it as the
example of what this node is for — and the leakage one, which is where week
5's findings stop being information and start being a gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.domain.plan_spec import PlanSpec
from app.domain.plan_validation import LeakageSummary, validate_plan, validate_plan_set
from app.domain.problem_spec import ProblemSpec
from app.ml.profiling import profile_frame


@pytest.fixture
def profile() -> dict:
    rng = np.random.default_rng(4)
    n = 600
    frame = pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "tenure": rng.integers(1, 60, size=n),
            "charges": np.round(rng.uniform(10, 200, size=n), 2),
            "last_activity": pd.to_datetime("2024-01-01") + pd.to_timedelta(range(n), unit="D"),
            "decided_on": pd.to_datetime("2024-02-01") + pd.to_timedelta(range(n), unit="D"),
            "churn": rng.integers(0, 2, size=n),
            "nothing": [None] * n,
            "same": [1] * n,
        }
    )
    return profile_frame(frame).profile


@pytest.fixture
def imbalanced_profile() -> dict:
    """5% positive class — where accuracy stops being honest."""
    n = 1000
    frame = pd.DataFrame(
        {
            "tenure": range(n),
            "charges": [float(i) for i in range(n)],
            "churn": [1 if i < 50 else 0 for i in range(n)],
        }
    )
    return profile_frame(frame).profile


def _problem(time_column: str | None = None, task: str = "binary_classification") -> ProblemSpec:
    return ProblemSpec(task_type=task, target="churn", time_column=time_column)  # type: ignore[arg-type]


def _plan(**overrides) -> PlanSpec:
    base = {
        "task_type": "binary_classification",
        "target": "churn",
        "feature_columns": ["tenure", "charges"],
        "model": {"model_key": "logistic_regression"},
        "validation": {"strategy": "stratified_kfold"},
        "metrics": ["pr_auc"],
        "primary_metric": "pr_auc",
    }
    base.update(overrides)
    return PlanSpec.model_validate(base)


def _codes(result) -> set[str]:
    return {issue.code for issue in result.issues}


def test_a_coherent_plan_passes(profile: dict) -> None:
    result = validate_plan(_plan(), problem=_problem(), profile=profile)

    assert result.is_valid
    assert not result.errors


# --- the rule hld.md names ----------------------------------------------------


def test_random_splitting_on_temporal_data_is_rejected(profile: dict) -> None:
    """The example `hld.md` gives for why this node exists.

    A random split trains on rows that came after the rows it scores itself
    on. The number it produces is inflated *and* looks excellent, which is the
    worst combination.
    """
    result = validate_plan(
        _plan(validation={"strategy": "stratified_kfold"}),
        problem=_problem(time_column="decided_on"),
        profile=profile,
    )

    assert not result.is_valid
    assert "PLAN_RANDOM_SPLIT_ON_TEMPORAL_DATA" in _codes(result)


def test_plain_kfold_is_rejected_on_temporal_data_too(profile: dict) -> None:
    result = validate_plan(
        _plan(validation={"strategy": "kfold"}),
        problem=_problem(time_column="decided_on"),
        profile=profile,
    )
    assert "PLAN_RANDOM_SPLIT_ON_TEMPORAL_DATA" in _codes(result)


def test_time_series_split_is_accepted_on_temporal_data(profile: dict) -> None:
    result = validate_plan(
        _plan(validation={"strategy": "time_series_split", "shuffle": False}),
        problem=_problem(time_column="decided_on"),
        profile=profile,
    )
    assert result.is_valid


def test_temporal_split_without_a_time_column_is_only_a_warning(profile: dict) -> None:
    """Over-cautious rather than wrong: row order may genuinely be meaningful."""
    result = validate_plan(
        _plan(validation={"strategy": "time_series_split", "shuffle": False}),
        problem=_problem(time_column=None),
        profile=profile,
    )

    assert result.is_valid
    assert "PLAN_TEMPORAL_SPLIT_WITHOUT_TIME_COLUMN" in _codes(result)


def test_stratified_splitting_is_rejected_for_regression() -> None:
    n = 400
    frame = pd.DataFrame({"tenure": range(n), "revenue": [float(i) for i in range(n)]})
    profile = profile_frame(frame).profile
    plan = PlanSpec.model_validate(
        {
            "task_type": "regression",
            "target": "revenue",
            "feature_columns": ["tenure"],
            "model": {"model_key": "ridge_regression"},
            "validation": {"strategy": "stratified_kfold"},
            "metrics": ["rmse"],
            "primary_metric": "rmse",
        }
    )

    result = validate_plan(plan, problem=_problem(task="regression"), profile=profile)
    # The target name differs, so the mismatch fires too — the strategy error
    # is the one under test.
    assert "PLAN_STRATIFIED_SPLIT_ON_REGRESSION" in _codes(result)


# --- leakage becomes a gate ---------------------------------------------------


def test_a_plan_using_a_critically_leaking_column_is_rejected(profile: dict) -> None:
    """Where week 5 stops being a report and starts being a control.

    A warning someone can click past is not a control, and the entire product
    exists to stop exactly this experiment from being run.
    """
    result = validate_plan(
        _plan(feature_columns=["tenure", "last_activity"]),
        problem=_problem(),
        profile=profile,
        leakage=LeakageSummary(critical_columns=frozenset({"last_activity"})),
    )

    assert not result.is_valid
    assert "PLAN_USES_LEAKING_COLUMN" in _codes(result)
    issue = next(i for i in result.errors if i.code == "PLAN_USES_LEAKING_COLUMN")
    assert issue.detail is not None and issue.detail["columns"] == ["last_activity"]


def test_a_suspected_leak_is_a_warning_not_a_block(profile: dict) -> None:
    """Week 5 is deliberate about confidence. Escalating a warning-level
    finding into a hard block here would discard that judgement one layer on.
    """
    result = validate_plan(
        _plan(feature_columns=["tenure", "customer_id"]),
        problem=_problem(),
        profile=profile,
        leakage=LeakageSummary(warning_columns=frozenset({"customer_id"})),
    )

    assert result.is_valid
    assert "PLAN_USES_SUSPECTED_LEAKING_COLUMN" in _codes(result)


def test_dropping_the_leaking_column_makes_the_plan_valid(profile: dict) -> None:
    """The fix the system is steering the planner toward."""
    result = validate_plan(
        _plan(feature_columns=["tenure", "charges"]),
        problem=_problem(),
        profile=profile,
        leakage=LeakageSummary(critical_columns=frozenset({"last_activity"})),
    )
    assert result.is_valid


# --- agreement with the problem and the data ----------------------------------


def test_a_plan_for_a_different_target_is_rejected(profile: dict) -> None:
    """An LLM asked to plan for churn can return a valid plan for something
    else. Both documents are well-formed, so only this check catches it."""
    result = validate_plan(
        _plan(target="charges", feature_columns=["tenure"]),
        problem=_problem(),
        profile=profile,
    )
    assert "PLAN_TARGET_MISMATCH" in _codes(result)


def test_a_hallucinated_feature_column_is_rejected(profile: dict) -> None:
    result = validate_plan(
        _plan(feature_columns=["tenure", "monthly_spend_growth"]),
        problem=_problem(),
        profile=profile,
    )
    assert "PLAN_UNKNOWN_FEATURE_COLUMN" in _codes(result)


def test_an_unknown_preprocessing_column_is_rejected(profile: dict) -> None:
    result = validate_plan(
        _plan(preprocessing=[{"kind": "drop_columns", "columns": ["ghost"]}]),
        problem=_problem(),
        profile=profile,
    )
    assert "PLAN_UNKNOWN_PREPROCESSING_COLUMN" in _codes(result)


def test_an_entirely_missing_column_cannot_be_a_feature(profile: dict) -> None:
    result = validate_plan(
        _plan(feature_columns=["tenure", "nothing"]), problem=_problem(), profile=profile
    )
    assert "PLAN_USES_EMPTY_COLUMN" in _codes(result)


def test_a_constant_column_is_only_a_warning(profile: dict) -> None:
    result = validate_plan(
        _plan(feature_columns=["tenure", "same"]), problem=_problem(), profile=profile
    )
    assert result.is_valid
    assert "PLAN_USES_CONSTANT_COLUMN" in _codes(result)


# --- metric appropriateness ---------------------------------------------------


def test_accuracy_is_rejected_as_primary_metric_on_an_imbalanced_target(
    imbalanced_profile: dict,
) -> None:
    """The most common way a tabular result is oversold.

    At a 5% positive rate, predicting "no" for everyone scores 95%. Blocking
    it before anything runs is the cheapest possible version of the product's
    whole value proposition.
    """
    result = validate_plan(
        _plan(metrics=["accuracy"], primary_metric="accuracy"),
        problem=_problem(),
        profile=imbalanced_profile,
    )

    assert not result.is_valid
    assert "PLAN_FRAGILE_PRIMARY_METRIC" in _codes(result)


def test_accuracy_is_allowed_as_a_reported_metric(imbalanced_profile: dict) -> None:
    """Reporting it is fine; leading with it is not."""
    result = validate_plan(
        _plan(metrics=["pr_auc", "accuracy"], primary_metric="pr_auc"),
        problem=_problem(),
        profile=imbalanced_profile,
    )
    assert result.is_valid


def test_accuracy_is_accepted_when_the_target_is_balanced(profile: dict) -> None:
    result = validate_plan(
        _plan(metrics=["accuracy"], primary_metric="accuracy"),
        problem=_problem(),
        profile=profile,
    )
    assert result.is_valid


# --- set-level rules ----------------------------------------------------------


def test_a_plan_set_without_a_baseline_is_rejected(profile: dict) -> None:
    """A candidate's score means nothing without a floor (CONTEXT.md §28).

    Checking plans only one at a time would let three strong candidates pass
    with nothing to compare them against.
    """
    results = validate_plan_set(
        [_plan(), _plan(model={"model_key": "random_forest_classifier"})],
        problem=_problem(),
        profile=profile,
    )

    assert not results[0].is_valid
    assert "PLAN_SET_HAS_NO_BASELINE" in _codes(results[0])


def test_a_plan_set_with_a_baseline_passes(profile: dict) -> None:
    results = validate_plan_set(
        [
            _plan(model={"model_key": "majority_class_baseline"}, is_baseline=True),
            _plan(),
        ],
        problem=_problem(),
        profile=profile,
    )
    assert all(result.is_valid for result in results)


def test_issues_carry_stable_codes_not_just_prose(profile: dict) -> None:
    """The API renders these, the reprompt path feeds them back, and week 11's
    Skeptic will consume the same shape. Three consumers that would otherwise
    each have to parse prose."""
    result = validate_plan(_plan(feature_columns=["ghost"]), problem=_problem(), profile=profile)
    for issue in result.issues:
        assert issue.code.isupper()
        assert issue.message
