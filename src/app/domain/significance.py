"""A paired two-sided t-test, with no scipy in the dependency tree.

Week 10 stored `per_fold_signed_delta` specifically so this moment could
happen: CONTEXT.md §35's worked example turns "the candidate scored 0.7%
higher" into a verdict only once a p-value exists — `p = 0.18` is what makes
"UNSUPPORTED" defensible rather than a hunch.

**Why hand-rolled rather than scipy.** `ml/association.py` already made this
call for mutual information, for the same two reasons that apply here: a
~50-line closed-form computation is exactly checkable against textbook
t-table values, and it keeps the whole non-sandbox app image free of a
dependency added for one function. `scipy.stats.ttest_rel` would compute the
same number; this module computes it via the elementary identity that makes
that computation possible without a stats library at all.

**The identity.** For a t-statistic on `df` degrees of freedom, the two-sided
p-value equals the regularized incomplete beta function evaluated at
`x = df / (df + t**2)`, `a = df / 2`, `b = 1/2`:

    P(|T| >= |t|) = I_x(df/2, 1/2)

This is Abramowitz & Stegun 26.7.1, and it is the same relationship that lets
`scipy.stats.t.sf` be implemented in terms of `scipy.special.betainc` — this
module implements the incomplete beta function itself (a continued-fraction
expansion, Numerical Recipes §6.4) rather than the t-distribution CDF
directly, because the incomplete beta is the piece with no closed form and
everything downstream of it is elementary.

Verified against the standard two-tailed α=0.05 critical values: df=1 gives
p=0.05 at t=12.706, df=4 at t=2.776, df=9 at t=2.262, df=19 at t=2.093 — the
exact boundary rows a printed t-table would show, and
`tests/unit/test_significance.py` checks every one of them.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

# The conventional two-sided threshold. Named and documented rather than a
# bare literal in the policy, for the same reason `_IMBALANCE_THRESHOLD` in
# `plan_validation.py` is: it is a product judgement, not a law of nature, and
# a reviewer should be able to find and argue with it in one place.
DEFAULT_ALPHA = 0.05

# Numerical Recipes' own constants for the continued fraction: enough
# iterations that it always converges for the df range this module actually
# sees (1-19, from `PlanSpec.validation.n_splits` bounded at 2-20), and a
# floor that keeps a near-zero denominator from becoming a division by
# exactly zero.
_MAX_ITERATIONS = 200
_CONVERGED = 3e-16
_MIN_MAGNITUDE = 1e-300


@dataclass(frozen=True)
class Significance:
    """The result of testing whether a set of paired deltas differs from zero.

    `computable` is `False` rather than the fields being silently zero when
    there are fewer than two deltas — the same rule `MetricSummary` follows
    for a single fold's standard deviation: "we did not measure this" and "we
    measured zero" are different facts, and collapsing them would let a
    two-fold comparison read as more certain than it is.
    """

    computable: bool
    n: int
    p_value: float | None = None
    # `None` specifically when every delta was numerically identical: the
    # limiting t-statistic is unbounded, and storing a literal infinity would
    # be the exact bug `metrics.value`'s finiteness CHECK exists to catch one
    # layer down. `p_value` still gets a definite answer in that case (the
    # limit is well-defined even though the statistic used to reach it is
    # not), so nothing about the verdict is lost.
    t_statistic: float | None = None
    degrees_of_freedom: int | None = None
    significant: bool = False
    alpha: float = DEFAULT_ALPHA


def paired_significance(deltas: Sequence[float], *, alpha: float = DEFAULT_ALPHA) -> Significance:
    """Two-sided paired t-test: does `deltas` differ from zero?

    Takes the per-fold *signed* deltas directly — `domain/evidence.py`
    already produces them as `candidate - baseline` (sign-adjusted for the
    metric's direction), and a two-sided test is symmetric under negation, so
    it does not matter whether the caller passes the signed or the raw
    version; the p-value comes out identical either way.
    """
    n = len(deltas)
    if n < 2:
        return Significance(computable=False, n=n, alpha=alpha)

    mean = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    df = n - 1

    if sd == 0.0:
        # Every fold agreed exactly. The limiting p-value is well-defined —
        # 0.0 if the constant effect is nonzero, 1.0 if it is exactly zero —
        # but the t-statistic that would produce it is unbounded, so it is
        # reported as unavailable rather than as `inf`.
        p_value = 1.0 if mean == 0.0 else 0.0
        return Significance(
            computable=True,
            n=n,
            p_value=p_value,
            t_statistic=None,
            degrees_of_freedom=df,
            significant=p_value < alpha,
            alpha=alpha,
        )

    t_statistic = mean / (sd / math.sqrt(n))
    x = df / (df + t_statistic * t_statistic)
    p_value = _regularized_incomplete_beta(x, df / 2.0, 0.5)

    return Significance(
        computable=True,
        n=n,
        p_value=p_value,
        t_statistic=t_statistic,
        degrees_of_freedom=df,
        significant=p_value < alpha,
        alpha=alpha,
    )


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """`I_x(a, b)`, via a continued-fraction expansion (Numerical Recipes §6.4).

    The workhorse under `paired_significance`: nothing above this line has any
    closed form, and everything below it is elementary. Split out as its own
    function because it is independently checkable — `I_x(0.5, 0.5) =
    (2/π)·arcsin(√x)` has a closed form for this one special case, which is
    exactly the identity `test_significance.py` uses to check it without
    trusting the continued fraction to check itself.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    # The log-space prefactor, `x**a * (1-x)**b / (a * B(a, b))`, computed via
    # `lgamma` rather than `math.beta`-style direct multiplication: `a` and
    # `b` here are at most a handful, but the direct product of gamma
    # functions overflows long before the ratio does, and log-space is the
    # standard fix.
    log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - log_beta)

    # The continued fraction converges fastest on one side of the symmetry
    # point; past it, `I_x(a,b) = 1 - I_{1-x}(b,a)` is used instead of forcing
    # slow convergence.
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _continued_fraction(a, b, x) / a
    return 1.0 - front * _continued_fraction(b, a, 1.0 - x) / b


def _continued_fraction(a: float, b: float, x: float) -> float:
    """Lentz's algorithm for the incomplete beta's continued fraction."""
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _MIN_MAGNITUDE:
        d = _MIN_MAGNITUDE
    d = 1.0 / d
    h = d

    for i in range(1, _MAX_ITERATIONS + 1):
        m2 = 2 * i
        even = i * (b - i) * x / ((qam + m2) * (a + m2))
        d = 1.0 + even * d
        if abs(d) < _MIN_MAGNITUDE:
            d = _MIN_MAGNITUDE
        c = 1.0 + even / c
        if abs(c) < _MIN_MAGNITUDE:
            c = _MIN_MAGNITUDE
        d = 1.0 / d
        h *= d * c

        odd = -(a + i) * (qab + i) * x / ((a + m2) * (qap + m2))
        d = 1.0 + odd * d
        if abs(d) < _MIN_MAGNITUDE:
            d = _MIN_MAGNITUDE
        c = 1.0 + odd / c
        if abs(c) < _MIN_MAGNITUDE:
            c = _MIN_MAGNITUDE
        d = 1.0 / d
        delta = d * c
        h *= delta

        if abs(delta - 1.0) < _CONVERGED:
            break

    return h


def t_critical(degrees_of_freedom: int, *, alpha: float = DEFAULT_ALPHA) -> float:
    """The two-sided critical value: the `t` whose two-sided p-value is exactly `alpha`.

    Found by bisection on the same `_regularized_incomplete_beta` the p-value uses, so the
    interval and the test cannot disagree (a mean whose interval excludes zero is
    significant at `alpha`, and conversely). p falls monotonically as |t| grows, which is
    what makes bisection valid; 200 halvings far exceed double precision.
    """
    if degrees_of_freedom < 1:
        raise ValueError("degrees_of_freedom must be at least 1")
    df = float(degrees_of_freedom)

    def p_two_sided(t: float) -> float:
        return _regularized_incomplete_beta(df / (df + t * t), df / 2.0, 0.5)

    low, high = 0.0, 1.0
    while p_two_sided(high) > alpha:  # grow until the bracket contains the root
        high *= 2.0
        if high > 1e6:
            raise ValueError("no critical value found; alpha is implausibly small")
    for _ in range(200):
        mid = (low + high) / 2.0
        if p_two_sided(mid) > alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


@dataclass(frozen=True)
class MeanInterval:
    mean: float
    low: float
    high: float
    n: int


def paired_interval(
    deltas: Sequence[float], *, alpha: float = DEFAULT_ALPHA
) -> MeanInterval | None:
    """The mean of `deltas` with a two-sided `1 - alpha` t-interval; `None` below two deltas.

    `None` rather than a zero-width interval: with one measurement the spread was not
    measured, and an interval of width zero would read as certainty.
    """
    n = len(deltas)
    if n < 2:
        return None
    mean = statistics.fmean(deltas)
    half = t_critical(n - 1, alpha=alpha) * statistics.stdev(deltas) / math.sqrt(n)
    return MeanInterval(mean=mean, low=mean - half, high=mean + half, n=n)
