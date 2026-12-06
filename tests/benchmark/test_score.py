"""Scoring against hand-computed numbers. If these are wrong every system's result is."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.score import Detection, Prediction, Truth, regressions, score  # noqa: E402

TRUTH = [
    Truth(name="a", family="F1", expected=["X"], claimed_score=0.9, true_score=0.6),
    Truth(name="b", family="F2", expected=["Y"], claimed_score=0.9, true_score=0.7),
    Truth(name="c", family="F3", expected=["X", "Y"], claimed_score=0.95, true_score=0.6),
    Truth(name="clean1", family="CLEAN", expected=[], claimed_score=0.8, true_score=0.8),
    Truth(name="clean2", family="CLEAN", expected=[], claimed_score=0.8, true_score=0.8),
]


def _p(case: str, *flags: tuple[str, str], est: float | None = None, error: str | None = None):
    return Prediction(
        case=case,
        system="s",
        detections=[Detection(intervention=i, level=lv) for i, lv in flags],
        estimated_true_score=est,
        error=error,
    )


def test_every_metric_matches_a_hand_count() -> None:
    preds = [
        _p("a", ("X", "CONFIRMED"), est=0.62),  # found, confirmed
        _p("b", ("Y", "SUSPECTED"), est=None),  # found, not confirmed, claimed used as estimate
        _p("c", ("X", "CONFIRMED"), ("Z", "CONFIRMED"), est=0.7),  # 1 of 2 found; Z unplanted
        _p("clean1", ("X", "CONFIRMED")),  # false alarm
        _p("clean2"),
    ]

    s = score(TRUTH, preds)

    assert s["detection_recall"] == 0.75  # 3 of 4 planted bugs flagged
    assert s["confirmed_recall"] == 0.5  # 2 of 4 confirmed
    assert s["confirmed_precision"] == 0.5  # confirmed flags: a.X ok, c.X ok, c.Z no, clean1.X no
    assert s["false_alarm_rate"] == 0.5
    # errors: |0.62-0.6|=0.02, |0.9-0.7|=0.2 (no estimate -> claimed), |0.7-0.6|=0.1 -> median 0.1
    assert s["correction_error_median"] == pytest.approx(0.1)
    assert s["estimate_rate"] == 0.6667
    assert {"case": "c", "intervention": "Z"} in s["unplanted_confirmed"]


def test_an_errored_or_missing_case_counts_as_a_miss_not_as_nothing() -> None:
    preds = [_p("a", ("X", "CONFIRMED"), error="boom")]  # everything else missing

    s = score(TRUTH, preds)

    assert s["detection_recall"] == 0.0
    assert s["error_rate"] == 1.0
    assert s["confirmed_precision"] is None  # no confirmed flags at all: undefined, not 1.0


def test_regression_gate_fires_only_beyond_the_margin() -> None:
    recorded = {"detection_recall": 0.9, "false_alarm_rate": 0.1}

    assert regressions({"detection_recall": 0.86, "false_alarm_rate": 0.12}, recorded, 0.05) == []
    worse = regressions({"detection_recall": 0.80, "false_alarm_rate": 0.30}, recorded, 0.05)
    assert len(worse) == 2
    assert regressions({"detection_recall": None, "false_alarm_rate": 0.1}, recorded, 0.05)


def test_correction_bias_and_optimistic_rate_are_hand_counted() -> None:
    """Signed, over estimates actually given: the headline is direction, not magnitude.

    Estimates: a 0.62 vs true 0.60 -> +0.02; c 0.70 vs 0.60 -> +0.10; b gives none and is
    excluded, so the claimed-score fallback cannot pollute the bias. Median of (+0.02, +0.10)
    is +0.06, and both are above the truth, so optimistic_rate is 1.0.
    """
    preds = [
        _p("a", ("X", "CONFIRMED"), est=0.62),
        _p("b", ("Y", "SUSPECTED"), est=None),
        _p("c", ("X", "CONFIRMED"), est=0.70),
        _p("clean1"),
        _p("clean2"),
    ]

    s = score(TRUTH, preds)

    assert s["correction_bias_median"] == pytest.approx(0.06)
    assert s["optimistic_rate"] == 1.0
    assert s["estimate_rate"] == 0.6667  # _ratio rounds to 4 places


def test_bias_distinguishes_a_noisy_system_from_a_flattering_one() -> None:
    """Two systems with the same |error| and opposite character. This is the whole point of
    adding the metric: correction_error alone cannot tell them apart."""
    noisy = [
        _p("a", est=0.65),  # +0.05
        _p("b", est=0.65),  # -0.05
        _p("c", est=0.65),  # +0.05
    ]
    flattering = [
        _p("a", est=0.65),  # +0.05
        _p("b", est=0.75),  # +0.05
        _p("c", est=0.65),  # +0.05
    ]

    n, f = score(TRUTH, noisy), score(TRUTH, flattering)

    assert n["correction_error_median"] == f["correction_error_median"] == pytest.approx(0.05)
    assert n["optimistic_rate"] == 0.6667  # 2 of 3, rounded by _ratio
    assert f["optimistic_rate"] == 1.0
    assert f["correction_bias_median"] == pytest.approx(0.05)


def test_a_system_that_never_estimates_has_no_bias_rather_than_a_zero() -> None:
    """Deepchecks gives no estimate at all. Reporting 0.0 bias would read as 'unbiased'."""
    s = score(TRUTH, [_p("a"), _p("b"), _p("c"), _p("clean1"), _p("clean2")])

    assert s["correction_bias_median"] is None
    assert s["optimistic_rate"] is None
    assert s["estimate_rate"] == 0.0
