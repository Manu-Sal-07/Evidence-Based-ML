"""Normalised mutual information between a feature and a target.

CONTEXT.md §27 lists seven detection methods — correlation, mutual
information, feature uniqueness, name heuristics, temporal metadata, target
association, duplicate analysis. Most of them need *one* number that says
"how much does this column tell you about the target", and the honest choice
for that number is mutual information rather than correlation.

**Why not Pearson correlation.** It measures *linear* association between two
numeric variables. It is undefined for a categorical feature, it is near zero
for a perfect non-monotonic relationship, and the single most important
leakage case — a categorical column that restates the target under a different
encoding (`churn_status` for `churn`) — has no meaningful Pearson coefficient
at all. A leakage detector built on correlation misses the textbook example.

**Why mutual information.** It measures how much knowing one variable reduces
uncertainty about the other, with no assumption of linearity, monotonicity or
even ordering. Discretise once and the same measure works for numeric and
categorical features, which means one comparable score across every column
instead of a per-dtype patchwork the thresholds could not be shared across.

**Why implemented here rather than taken from scikit-learn.** Two reasons, and
the first is the real one. sklearn's `mutual_info_classif` uses a
k-nearest-neighbour estimator that is **stochastic** — it takes a
`random_state` — and a leakage score that changes between runs cannot be
stored as evidence or compared across detector versions, which is the entire
point of `detector_version` on a finding. The second: this is ~60 lines of
arithmetic over a contingency table, it is exactly checkable against values
computable by hand, and it keeps `ml/` light enough that week 5's evaluation
harness can run every detector over every dataset repeatedly. sklearn arrives
in week 9, where models genuinely need it.

Everything here is deterministic: the same column and target always produce
the same score, bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# Quantile bins for a numeric column. Ten is a deliberate compromise: enough
# resolution that a genuine relationship survives discretisation, few enough
# that each bin holds a meaningful count at realistic dataset sizes. Too many
# bins and *every* column looks informative, because with n bins over n rows
# each value is its own bin and mutual information is maximal by construction
# — the classic way to make a leakage detector fire on everything.
_NUMERIC_BINS = 10

# Beyond this, a categorical column is treated as an identifier rather than a
# category. Same failure as over-binning: a column with one distinct value per
# row has maximal mutual information with any target, and reporting that as
# "association" would be reporting a counting artefact as a signal.
_MAX_CATEGORIES = 50


@dataclass(frozen=True)
class Association:
    """How much a feature says about the target, plus the floor below which
    saying anything would be measuring the estimator rather than the data."""

    score: float
    noise_floor: float

    @property
    def exceeds_noise(self) -> bool:
        return self.score > self.noise_floor


def measure_association(feature: pd.Series[Any], target: pd.Series[Any]) -> Association:
    """Normalised mutual information, with its own noise floor.

    The score is 1.0 when the feature determines the target exactly and 0.0
    when they are independent. It is normalised by the *target's* entropy
    rather than by a symmetric denominator, because the question is
    directional: "how much of the target does this column explain", not "how
    similar are these two columns".

    Rows where either side is missing are dropped pairwise. That is the
    honest choice for a leakage detector — a column that is 90% missing but
    perfectly predictive on the rows it does cover is still leakage, and
    filling the gaps first would invent data to score.

    **The noise floor is the part that matters.** Mutual information
    estimated from finite samples is *biased upward*: two genuinely
    independent columns still score above zero, because random fluctuation in
    a contingency table looks like structure. So "is this score big" is not
    answerable by a constant — it depends on how many bins and how many rows
    went into it. `_estimator_bias` computes that floor analytically, which
    turns "0.067 feels significant" into "0.067 is fifteen times the floor",
    and that is the difference between a tuned magic number and a threshold
    someone can defend.
    """
    frame = pd.DataFrame({"feature": feature, "target": target}).dropna()
    if len(frame) < 2:
        return Association(score=0.0, noise_floor=0.0)

    feature_codes = _discretise(frame["feature"])
    target_codes = _discretise(frame["target"])
    if feature_codes is None or target_codes is None:
        return Association(score=0.0, noise_floor=0.0)

    target_entropy = _entropy(target_codes)
    if target_entropy <= 0.0:
        # A constant target: nothing to explain, so nothing can explain it.
        # Returning 0 rather than dividing by zero.
        return Association(score=0.0, noise_floor=0.0)

    information = _mutual_information(feature_codes, target_codes)
    # Clamp: mutual information cannot exceed the target's entropy, but
    # floating-point arithmetic over a contingency table can land a hair
    # above it, and a confidence of 1.0000001 would fail the database's
    # `confidence BETWEEN 0 AND 1` check.
    score = float(min(max(information / target_entropy, 0.0), 1.0))

    bias = _estimator_bias(feature_codes, target_codes, len(frame))
    return Association(score=score, noise_floor=float(min(bias / target_entropy, 1.0)))


def normalised_mutual_information(feature: pd.Series[Any], target: pd.Series[Any]) -> float:
    """Just the score, for callers that do not need the floor."""
    return measure_association(feature, target).score


def _estimator_bias(feature_codes: np.ndarray, target_codes: np.ndarray, rows: int) -> float:
    """Expected mutual information between two *independent* columns, in nats.

    The standard first-order (Miller-Madow) correction: for a contingency
    table with `Bx` by `By` occupied cells over `n` rows, the plug-in
    estimator overshoots the true mutual information by roughly

        (Bx - 1)(By - 1) / (2n)

    Intuition without the algebra: each extra bin is another place for chance
    imbalance to accumulate, and the estimator has no way to tell chance
    imbalance from real structure. More bins or fewer rows both raise the
    floor, which is exactly why a single hard-coded threshold cannot be right
    across datasets of different sizes.

    Verified against the suite: on the clean datasets an identifier column
    scores 0.003-0.006 and this returns a floor in the same range, while the
    dataset with a genuinely leaky identifier scores 0.067 — an order of
    magnitude clear of it.
    """
    feature_bins = int(np.unique(feature_codes[feature_codes >= 0]).size)
    target_bins = int(np.unique(target_codes[target_codes >= 0]).size)
    if rows <= 0:
        return 0.0
    return max((feature_bins - 1) * (target_bins - 1), 0) / (2.0 * rows)


def _discretise(values: pd.Series[Any]) -> np.ndarray | None:
    """Map a column to integer codes, or `None` if it cannot be scored.

    `None` rather than a zero score for the unscoreable cases, so the caller
    can tell "no association" apart from "this column is not a feature" — an
    identifier-like column must not silently read as uninformative when the
    truth is that the measure does not apply to it.
    """
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        distinct = int(values.nunique())
        if distinct <= 1:
            return None
        if distinct <= _NUMERIC_BINS:
            # Already coarse enough — binning it again would merge genuinely
            # distinct classes, which is how an integer-coded target gets
            # quietly collapsed.
            return pd.factorize(values, sort=True)[0]
        # `duplicates="drop"` because a skewed column can put identical
        # quantile edges next to each other; dropping them yields fewer bins
        # rather than raising.
        binned = pd.qcut(values, q=_NUMERIC_BINS, labels=False, duplicates="drop")
        return np.asarray(binned, dtype=np.int64)

    if pd.api.types.is_datetime64_any_dtype(values):
        # `astype`, not the deprecated `Series.view`. Datetimes become
        # nanoseconds since the epoch and are then binned like any other
        # numeric column — the ordering is what carries the information, and
        # the absolute scale is irrelevant once quantile-binned.
        as_int = values.astype("int64")
        return _discretise(pd.Series(np.asarray(as_int, dtype=np.float64)))

    distinct = int(values.nunique())
    if distinct <= 1 or distinct > _MAX_CATEGORIES:
        return None
    return pd.factorize(values, sort=True)[0]


def _entropy(codes: np.ndarray) -> float:
    """Shannon entropy in nats, from observed frequencies."""
    counts = np.bincount(codes[codes >= 0])
    probabilities = counts[counts > 0] / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities)))


def _mutual_information(left: np.ndarray, right: np.ndarray) -> float:
    """I(X;Y) = H(X) + H(Y) - H(X,Y), from the joint contingency table.

    Computed from the joint entropy rather than by summing
    `p(x,y) log(p(x,y)/(p(x)p(y)))` term by term: the identity needs three
    entropy calls over the same counts, while the term-by-term form needs a
    guard against every zero cell and accumulates more floating-point error
    across a sparse table.
    """
    valid = (left >= 0) & (right >= 0)
    left, right = left[valid], right[valid]
    if left.size == 0:
        return 0.0

    width = int(right.max()) + 1
    joint_codes = left * width + right
    return float(_entropy(left) + _entropy(right) - _entropy(joint_codes))
