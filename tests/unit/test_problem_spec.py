"""Unit tests for `ProblemSpec` validation.

This is the contract week 6's `understand_problem` LLM node must satisfy. Its
value is entirely in what it *rejects*, so most of these tests are rejections
— and every one of them is a mistake a model could plausibly make while
producing perfectly well-formed JSON.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.domain.errors import InvalidInputError
from app.domain.problem_spec import ProblemSpec, validate_against_profile
from app.ml.profiling import profile_frame


@pytest.fixture
def profile() -> dict:
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {
            "customer_id": np.arange(1, 401),
            "tenure": rng.integers(1, 60, size=400),
            "charges": np.round(rng.uniform(10, 200, size=400), 2),
            "segment": rng.choice(["a", "b", "c"], size=400),
            "churn": rng.integers(0, 2, size=400),
            "constant": [1] * 400,
            "signed_up": pd.to_datetime("2024-01-01") + pd.to_timedelta(range(400), unit="D"),
        }
    )
    return profile_frame(frame).profile


def test_a_valid_spec_is_accepted(profile: dict) -> None:
    spec = validate_against_profile(
        task_type="binary_classification", target="churn", time_column="signed_up", profile=profile
    )

    assert spec == ProblemSpec(
        task_type="binary_classification", target="churn", time_column="signed_up"
    )
    assert spec.is_classification


def test_a_target_that_is_not_in_the_profile_is_rejected(profile: dict) -> None:
    """`hld.md`'s node table lists exactly this as the guard on the LLM node.

    An LLM producing schema-valid JSON naming a column that does not exist is
    the single most likely failure of that node.
    """
    with pytest.raises(InvalidInputError, match="target column is not present"):
        validate_against_profile(
            task_type="binary_classification", target="chrun", time_column=None, profile=profile
        )


def test_the_rejection_message_does_not_echo_the_dataset_schema(profile: dict) -> None:
    """This message can reach an LLM retry prompt in week 6.

    Echoing every column name back into a prompt is how a dataset's contents
    start steering generation — a prompt-injection surface created by an
    error message.
    """
    with pytest.raises(InvalidInputError) as caught:
        validate_against_profile(
            task_type="binary_classification", target="nope", time_column=None, profile=profile
        )

    message = str(caught.value)
    assert "customer_id" not in message
    assert "segment" not in message


def test_a_constant_target_is_rejected(profile: dict) -> None:
    """No model can learn from it and every metric would be meaningless —
    so it is caught before any compute is spent rather than after."""
    with pytest.raises(InvalidInputError, match="constant"):
        validate_against_profile(
            task_type="binary_classification", target="constant", time_column=None, profile=profile
        )


def test_binary_classification_requires_exactly_two_classes(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="exactly two distinct values"):
        validate_against_profile(
            task_type="binary_classification", target="segment", time_column=None, profile=profile
        )


def test_multiclass_requires_three_or_more_classes(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="three or more classes"):
        validate_against_profile(
            task_type="multiclass_classification",
            target="churn",
            time_column=None,
            profile=profile,
        )


def test_a_continuous_column_cannot_be_a_classification_target(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="continuous target"):
        validate_against_profile(
            task_type="multiclass_classification",
            target="charges",
            time_column=None,
            profile=profile,
        )


def test_regression_requires_a_numeric_target(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="numeric target"):
        validate_against_profile(
            task_type="regression", target="segment", time_column=None, profile=profile
        )


def test_an_unknown_task_type_is_rejected(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="unknown task type"):
        validate_against_profile(
            task_type="clustering", target="churn", time_column=None, profile=profile
        )


def test_a_time_column_must_actually_be_a_date(profile: dict) -> None:
    """The prediction cutoff is compared against other dates. A non-date
    cutoff would make every temporal comparison meaningless — and silently,
    since comparing integers succeeds."""
    with pytest.raises(InvalidInputError, match="not a date"):
        validate_against_profile(
            task_type="binary_classification",
            target="churn",
            time_column="tenure",
            profile=profile,
        )


def test_a_time_column_not_in_the_profile_is_rejected(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="time column is not present"):
        validate_against_profile(
            task_type="binary_classification",
            target="churn",
            time_column="event_at",
            profile=profile,
        )


def test_the_time_column_cannot_be_the_target(profile: dict) -> None:
    with pytest.raises(InvalidInputError, match="must be different columns"):
        validate_against_profile(
            task_type="binary_classification",
            target="signed_up",
            time_column="signed_up",
            profile=profile,
        )


def test_a_string_date_column_is_recognised_as_a_valid_cutoff() -> None:
    """The case that motivated date inference in the first place.

    CSV has no types, so a date column arrives as `object`. Before week 5's
    `ml/columns.py` the profile called it "categorical" and this validation
    would have rejected a perfectly good cutoff — making temporal leakage
    undetectable on every real CSV.
    """
    frame = pd.DataFrame(
        {
            "churn": [0, 1] * 100,
            "event_date": [f"2024-{1 + i % 12:02d}-15" for i in range(200)],
        }
    )
    profile = profile_frame(frame).profile

    spec = validate_against_profile(
        task_type="binary_classification",
        target="churn",
        time_column="event_date",
        profile=profile,
    )
    assert spec.time_column == "event_date"


def test_an_integer_column_is_never_mistaken_for_a_date() -> None:
    """Pandas will read an integer as nanoseconds since the epoch.

    Without an explicit numeric-first check, `tenure_months` becomes a set of
    1970 timestamps and a candidate prediction cutoff — after which every
    temporal finding would be derived from a fiction.
    """
    frame = pd.DataFrame({"churn": [0, 1] * 100, "tenure_months": list(range(200))})
    profile = profile_frame(frame).profile

    tenure = next(c for c in profile["columns"] if c["name"] == "tenure_months")
    assert tenure["semantic_type"] == "integer"
