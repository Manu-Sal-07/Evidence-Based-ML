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
