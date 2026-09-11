"""Unit tests for the scoring arithmetic.

Deliberately no datasets and no detectors here — `score` takes sets of
`(code, column)` pairs, so its correctness is checkable with literals. If the
scorer itself were only exercised through the full pipeline, a bug in it would
look exactly like a bug in a detector.
"""

from __future__ import annotations

from app.ml.evaluation import DetectorScore, predictions_from, score
from app.ml.profiling import Finding


def test_perfect_predictions_score_one() -> None:
    report = score([("d1", {("A", "x")}, {("A", "x")})])

    assert report.per_code["A"].precision == 1.0
    assert report.per_code["A"].recall == 1.0


def test_a_miss_lowers_recall_but_not_precision() -> None:
    """The asymmetry that matters: a false negative is leakage that ships."""
    report = score([("d1", {("A", "x")}, {("A", "x"), ("A", "y")})])

    assert report.per_code["A"].recall == 0.5
    assert report.per_code["A"].precision == 1.0
    assert report.per_code["A"].false_negatives == 1


def test_a_false_alarm_lowers_precision_but_not_recall() -> None:
    report = score([("d1", {("A", "x"), ("A", "z")}, {("A", "x")})])

    assert report.per_code["A"].precision == 0.5
    assert report.per_code["A"].recall == 1.0


def test_codes_are_scored_independently() -> None:
    """A single blended number would let a strong detector hide a broken one.

    That is the whole reason `detector_version` sits on each finding — being
    able to say which specific detector got better or worse.
    """
    report = score(
        [
            ("d1", {("A", "x"), ("B", "q")}, {("A", "x")}),
            ("d2", {("A", "y")}, {("A", "y"), ("B", "r")}),
        ]
    )

    assert report.per_code["A"].precision == 1.0
    assert report.per_code["A"].recall == 1.0
    assert report.per_code["B"].precision == 0.0
    assert report.per_code["B"].recall == 0.0


def test_a_detector_that_never_fires_scores_perfect_precision_and_zero_recall() -> None:
    """Not a loophole — the two are always reported together.

    Precision alone would make silence look like excellence, which is exactly
    why the gate test asserts both.
    """
    report = score([("d1", set(), {("A", "x")})])

    assert report.per_code["A"].precision == 1.0
    assert report.per_code["A"].recall == 0.0
    assert report.per_code["A"].f1 == 0.0


def test_false_positives_on_clean_datasets_are_tracked_separately() -> None:
    """These are the ones users notice and the ones that erode trust."""
    report = score(
        [
            ("clean_one", {("A", "x")}, set()),
            ("leaky_one", {("A", "y")}, {("A", "y")}),
        ]
    )

    assert report.false_positives_on_clean == [("clean_one", ("A", "x"))]


def test_a_clean_dataset_with_no_predictions_contributes_nothing() -> None:
    report = score([("clean", set(), set())])

    assert report.false_positives_on_clean == []
    assert report.datasets_evaluated == 1


def test_overall_aggregates_across_codes() -> None:
    report = score(
        [
            ("d1", {("A", "x"), ("B", "z")}, {("A", "x")}),
            ("d2", set(), {("B", "w")}),
        ]
    )
    overall = report.overall

    assert overall.true_positives == 1
    assert overall.false_positives == 1
    assert overall.false_negatives == 1


def test_f1_is_the_harmonic_mean() -> None:
    detector_score = DetectorScore(code="A", true_positives=1, false_positives=1, false_negatives=1)

    assert detector_score.precision == 0.5
    assert detector_score.recall == 0.5
    assert detector_score.f1 == 0.5


def test_predictions_drop_confidence_and_severity() -> None:
    """The suite's ground truth answers "is there leakage in this column",
    not "with what confidence". Labelling confidences would mean asserting on
    a number nobody can independently verify."""
    findings = [
        Finding(
            code="LEAKAGE_TEMPORAL",
            severity="critical",
            detector="leakage",
            detector_version="1.0.0",
            column_name="activity_date",
            confidence=1.0,
        ),
        Finding(
            code="LEAKAGE_TEMPORAL",
            severity="critical",
            detector="leakage",
            detector_version="1.0.0",
            column_name="activity_date",
            confidence=0.4,
        ),
    ]

    # Both findings collapse to one prediction: the pair is what is labelled.
    assert predictions_from(findings) == {("LEAKAGE_TEMPORAL", "activity_date")}
