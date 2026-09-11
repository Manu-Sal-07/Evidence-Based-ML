"""Unit tests for the mutual-information measure.

Asserted against values computable by hand wherever possible. That is the
whole justification for implementing this rather than importing it: if the
numbers cannot be checked independently, a home-grown statistic is a liability
rather than an asset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.ml.association import (
    measure_association,
    normalised_mutual_information,
)


def test_a_feature_that_determines_the_target_scores_one() -> None:
    """Perfect determination is the anchor at the top of the scale.

    Deliberately a *re-encoding* — different dtype, different values, no
    shared representation — because that is the leakage case, and a measure
    that only recognised identical columns would be useless for it.
    """
    target = pd.Series([0, 1, 0, 1] * 50)
    feature = target.map({0: "ACTIVE", 1: "CHURNED"})

    assert normalised_mutual_information(feature, target) == 1.0


def test_an_independent_feature_scores_near_zero() -> None:
    rng = np.random.default_rng(7)
    target = pd.Series(rng.integers(0, 2, size=2000))
    feature = pd.Series(rng.normal(size=2000))

    assert normalised_mutual_information(feature, target) < 0.05


def test_a_constant_feature_scores_zero() -> None:
    target = pd.Series([0, 1] * 100)
    assert normalised_mutual_information(pd.Series([5] * 200), target) == 0.0


def test_a_constant_target_scores_zero_rather_than_dividing_by_zero() -> None:
    """Normalisation is by the target's entropy, which is 0 here."""
    feature = pd.Series(range(200))
    assert normalised_mutual_information(feature, pd.Series([1] * 200)) == 0.0


def test_score_never_exceeds_one() -> None:
    """The database CHECK is `confidence BETWEEN 0 AND 1`.

    Floating-point arithmetic over a contingency table can land a hair above
    the target's entropy, and a confidence of 1.0000001 would fail the insert
    — a long way from the arithmetic that caused it.
    """
    target = pd.Series([0, 1, 2] * 100)
    feature = target.astype(str)

    assert 0.0 <= normalised_mutual_information(feature, target) <= 1.0


def test_a_nonmonotonic_relationship_is_detected_where_correlation_would_miss_it() -> None:
    """The concrete argument for MI over Pearson correlation.

    `target = 1` at both extremes of the feature and `0` in the middle. The
    feature determines the target exactly, and Pearson correlation is
    approximately zero because the relationship is symmetric about the mean.
    """
    feature = pd.Series(list(range(-100, 101)))
    target = (feature.abs() > 50).astype(int)

    # Pearson is exactly 0.0 here — the relationship is symmetric about the
    # mean, so every positive deviation is cancelled by a negative one.
    assert abs(float(np.corrcoef(feature, target)[0, 1])) < 0.05
    # MI measures 0.80 rather than 1.0, and the gap is quantile binning
    # rather than a defect: the threshold at |x| = 50 falls inside a bin, so
    # two of the ten bins are mixed. A detector that needs 1.0 to fire would
    # be brittle for exactly this reason, which is why the thresholds in
    # ml/leakage.py sit well below it.
    assert normalised_mutual_information(feature, target) > 0.75


def test_missing_values_are_dropped_pairwise_not_filled() -> None:
    """A mostly-missing but perfectly predictive column is still leakage.

    Imputing first would invent data and then score the invention.
    """
    target = pd.Series([0, 1] * 100)
    # Keeps indices 0,1 of every group of four, so the surviving rows still
    # contain both target classes. Masking on `% 4 != 0` would have kept only
    # even indices — where this target is always 0 — and measured a constant
    # column against a constant target.
    feature = target.map({0: "a", 1: "b"}).mask(pd.Series(range(200)) % 4 > 1)

    assert feature.isna().mean() == 0.5
    assert normalised_mutual_information(feature, target) == 1.0


def test_identity_of_measure_is_deterministic() -> None:
    """A score that changes between runs cannot be stored as evidence.

    This is the property that ruled out sklearn's kNN estimator, which takes
    a `random_state`.
    """
    rng = np.random.default_rng(3)
    feature = pd.Series(rng.normal(size=500))
    target = pd.Series(rng.integers(0, 2, size=500))

    scores = {normalised_mutual_information(feature, target) for _ in range(5)}
    assert len(scores) == 1


# --- the noise floor ----------------------------------------------------------


def test_noise_floor_grows_as_rows_shrink() -> None:
    """Fewer rows, more room for chance to look like structure.

    This is why a single hard-coded threshold cannot be right across datasets
    of different sizes, and why the identifier detector compares against this
    rather than a constant.
    """
    rng = np.random.default_rng(11)
    large = measure_association(
        pd.Series(rng.normal(size=5000)), pd.Series(rng.integers(0, 2, size=5000))
    )
    small = measure_association(
        pd.Series(rng.normal(size=100)), pd.Series(rng.integers(0, 2, size=100))
    )

    assert small.noise_floor > large.noise_floor


def test_independent_columns_score_at_or_below_their_noise_floor() -> None:
    """The floor has to actually describe independent data to be useful.

    Averaged over several seeds rather than asserted on one: a single draw
    can land above the floor by chance, and a test that pretends otherwise
    would be flaky by construction.
    """
    exceeded = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        association = measure_association(
            pd.Series(rng.normal(size=2000)), pd.Series(rng.integers(0, 2, size=2000))
        )
        if association.score > association.noise_floor * 3:
            exceeded += 1

    assert exceeded <= 1, f"{exceeded}/20 independent draws cleared 3x the noise floor"


def test_a_genuinely_informative_column_clears_the_floor_by_far() -> None:
    target = pd.Series([0, 1] * 500)
    feature = target.map({0: "x", 1: "y"})

    association = measure_association(feature, target)

    assert association.exceeds_noise
    assert association.score > association.noise_floor * 50
