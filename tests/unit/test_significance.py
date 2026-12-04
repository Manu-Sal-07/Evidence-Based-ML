"""The t-test, checked against a printed t-table before anything trusts it.

`domain/significance.py`'s whole justification is that it is checkable by
hand. This file is that check: every critical-value assertion below is a row
you could read off the back of a statistics textbook, not a number this
module invented and then confirmed against itself.
"""

from __future__ import annotations

import math

import pytest

from app.domain.significance import (
    DEFAULT_ALPHA,
    _regularized_incomplete_beta,
    paired_significance,
)

# --- the incomplete beta function, checked against its one closed-form case ---


def test_incomplete_beta_at_the_boundaries() -> None:
    assert _regularized_incomplete_beta(0.0, 2.0, 3.0) == 0.0
    assert _regularized_incomplete_beta(1.0, 2.0, 3.0) == 1.0


def test_incomplete_beta_half_half_matches_its_closed_form() -> None:
    """I_x(0.5, 0.5) = (2/pi) * arcsin(sqrt(x)) — a textbook identity.

    This is the case the t-test itself always calls (`b` is fixed at 0.5), so
    checking it against a *second*, independent formula is what stops the
    continued fraction from merely agreeing with itself.
    """
    for x in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99):
        expected = (2.0 / math.pi) * math.asin(math.sqrt(x))
        assert _regularized_incomplete_beta(x, 0.5, 0.5) == pytest.approx(expected, abs=1e-12)


def test_incomplete_beta_is_symmetric() -> None:
    """I_x(a, b) = 1 - I_{1-x}(b, a), the identity the fast-convergence branch relies on."""
    assert _regularized_incomplete_beta(0.3, 2.0, 5.0) == pytest.approx(
        1.0 - _regularized_incomplete_beta(0.7, 5.0, 2.0), abs=1e-12
    )


# --- the t-test itself, against the standard two-tailed alpha=0.05 table ------

# (degrees_of_freedom, critical_t) pairs read directly off a printed table.
# `n_folds = df + 1`, and folds are constructed so their sample mean and
# stdev land exactly on these values: mean 1.0, stdev chosen so
# `t = mean / (stdev / sqrt(n))` equals the table's critical value.
_TWO_TAILED_005_CRITICAL_T = {
    1: 12.706,
    2: 4.303,
    4: 2.776,
    9: 2.262,
    19: 2.093,
}


def _deltas_for(df: int, t: float) -> list[float]:
    """Two folds whose mean and stdev produce exactly statistic `t` at `df`."""
    n = df + 1
    # For n=2, sample stdev from two points a and -a (mean 0) is a*sqrt(2);
    # solved backwards from a target t is fiddly for n=2, so build every case
    # the same general way: n-1 folds at -1 and one fold at (n-1), which has
    # mean 0... instead, simplest robust construction: alternate +1/-1 around
    # a nonzero centre, then scale to hit the target t exactly.
    if n == 2:
        # mean m, stdev s*sqrt(2) for values {m-s, m+s}; pick s=1, solve m.
        # t = m / (sqrt(2) / sqrt(2)) = m / 1 => m = t (since stdev=sqrt(2),
        # standard error = sqrt(2)/sqrt(2) = 1).
        return [t - 1.0, t + 1.0]
    values = [1.0] * (n - 1) + [-(n - 1.0)]  # mean 0, nonzero stdev, n values
    import statistics as _stats

    base_mean = _stats.fmean(values)
    base_sd = _stats.stdev(values)
    assert base_mean == pytest.approx(0.0, abs=1e-9)
    # Shift every value by `shift` so the new mean is `shift` (stdev is
    # translation-invariant) and solve for the shift that makes
    # shift / (base_sd / sqrt(n)) == t.
    shift = t * base_sd / math.sqrt(n)
    return [v + shift for v in values]


@pytest.mark.parametrize(("df", "critical_t"), sorted(_TWO_TAILED_005_CRITICAL_T.items()))
def test_matches_the_printed_two_tailed_table_at_alpha_05(df: int, critical_t: float) -> None:
    result = paired_significance(_deltas_for(df, critical_t))

    assert result.computable
    assert result.degrees_of_freedom == df
    assert result.p_value == pytest.approx(0.05, abs=2e-4)
    assert result.t_statistic == pytest.approx(critical_t, rel=1e-3)


@pytest.mark.parametrize(("df", "critical_t"), sorted(_TWO_TAILED_005_CRITICAL_T.items()))
def test_just_past_the_critical_value_is_significant(df: int, critical_t: float) -> None:
    result = paired_significance(_deltas_for(df, critical_t * 1.5))
    assert result.significant is True


@pytest.mark.parametrize(("df", "critical_t"), sorted(_TWO_TAILED_005_CRITICAL_T.items()))
def test_just_short_of_the_critical_value_is_not_significant(df: int, critical_t: float) -> None:
    result = paired_significance(_deltas_for(df, critical_t * 0.5))
    assert result.significant is False


def test_the_test_is_symmetric_under_negation() -> None:
    """A two-sided test cannot care which direction the effect points."""
    positive = paired_significance([0.02, 0.03, 0.01, 0.025])
    negative = paired_significance([-0.02, -0.03, -0.01, -0.025])
    assert positive.p_value == pytest.approx(negative.p_value or 0.0, abs=1e-12)
    assert positive.t_statistic == pytest.approx(-(negative.t_statistic or 0.0), abs=1e-9)


def test_zero_mean_is_never_significant() -> None:
    result = paired_significance([0.01, -0.01, 0.02, -0.02])
    assert result.significant is False
    assert result.p_value is not None
    assert result.p_value > 0.9


# --- edge cases -----------------------------------------------------------


def test_fewer_than_two_deltas_is_not_computable() -> None:
    assert paired_significance([]).computable is False
    assert paired_significance([0.05]).computable is False


def test_identical_nonzero_deltas_are_maximally_significant_without_a_finite_t() -> None:
    """Every fold agreed exactly: the limit is definite even though the statistic is not.

    `t -> infinity` here, and storing that literally would be exactly the bug
    `metrics.value`'s finiteness CHECK exists to catch one layer down — so
    `t_statistic` reports `None` while `p_value` still reports the answer the
    limit actually has.
    """
    result = paired_significance([0.05, 0.05, 0.05, 0.05])

    assert result.computable
    assert result.t_statistic is None
    assert result.p_value == 0.0
    assert result.significant is True


def test_identical_zero_deltas_are_never_significant() -> None:
    result = paired_significance([0.0, 0.0, 0.0])

    assert result.computable
    assert result.t_statistic is None
    assert result.p_value == 1.0
    assert result.significant is False


def test_alpha_is_configurable_and_named_not_hardcoded() -> None:
    """The threshold is a product judgement (`plan_validation.py`'s own framing
    for `_IMBALANCE_THRESHOLD`), so a caller must be able to move it without
    editing this module."""
    deltas = _deltas_for(4, _TWO_TAILED_005_CRITICAL_T[4])
    strict = paired_significance(deltas, alpha=0.01)
    lenient = paired_significance(deltas, alpha=0.10)

    assert strict.significant is False  # 0.05 does not clear a 0.01 bar
    assert lenient.significant is True  # 0.05 clears a 0.10 bar
    assert strict.alpha == 0.01
    assert lenient.alpha == 0.10
    assert DEFAULT_ALPHA == 0.05


@pytest.mark.parametrize(
    ("df", "expected"),
    [(1, 12.706), (4, 2.776), (9, 2.262), (19, 2.093), (29, 2.045)],
)
def test_t_critical_matches_the_printed_t_table(df: int, expected: float) -> None:
    from app.domain.significance import t_critical

    assert t_critical(df) == pytest.approx(expected, abs=0.001)


def test_the_interval_excludes_zero_exactly_when_the_test_is_significant() -> None:
    from app.domain.significance import paired_interval, paired_significance

    for deltas in ([0.02, 0.03, 0.01, 0.025, 0.02], [0.02, -0.03, 0.01, -0.025, 0.0]):
        interval = paired_interval(deltas)
        assert interval is not None
        excludes_zero = interval.low > 0 or interval.high < 0
        assert excludes_zero == paired_significance(deltas).significant


def test_one_measurement_has_no_interval() -> None:
    from app.domain.significance import paired_interval

    assert paired_interval([0.05]) is None
