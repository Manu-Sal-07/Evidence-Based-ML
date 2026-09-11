"""Unit tests for the leakage detectors.

The evaluation suite in `test_leakage_evaluation.py` measures how well they do
in aggregate. These tests pin the *behaviour* of each one individually — the
cases where a detector must fire, must not fire, and must stay quiet because
another detector already explained the column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.domain.problem_spec import ProblemSpec, validate_against_profile
from app.ml.leakage import (
    DEFAULT_DETECTORS,
    DETECTOR_VERSION,
    HighAssociationDetector,
    IdentifierLeakageDetector,
    LeakageContext,
    TargetDuplicateDetector,
    TemporalLeakageDetector,
    run_detectors,
)
from app.ml.profiling import Finding, profile_frame


def _context(frame: pd.DataFrame, target: str, time_column: str | None = None) -> LeakageContext:
    """Build a context the way the application layer does — through a real
    profile and a validated spec, so the detectors see the inputs they
    actually receive rather than hand-made ones."""
    profile = profile_frame(frame).profile
    spec = validate_against_profile(
        task_type="binary_classification",
        target=target,
        time_column=time_column,
        profile=profile,
    )
    return LeakageContext(frame=frame, profile=profile, spec=spec)


def _frame(n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "tenure": rng.integers(1, 60, size=n),
            "charges": np.round(rng.uniform(10, 200, size=n), 2),
            "churn": rng.integers(0, 2, size=n),
        }
    )


# --- temporal -----------------------------------------------------------------


def test_temporal_detector_flags_a_date_after_the_cutoff() -> None:
    frame = _frame()
    cutoff = pd.to_datetime("2024-01-01") + pd.to_timedelta(range(len(frame)), unit="D")
    frame["decision_date"] = cutoff
    frame["activity_date"] = cutoff + pd.to_timedelta(10, unit="D")

    findings = TemporalLeakageDetector().run(_context(frame, "churn", "decision_date"))

    assert len(findings) == 1
    assert findings[0].column_name == "activity_date"
    assert findings[0].severity == "critical"
    assert findings[0].detail["rows_after_cutoff"] == len(frame)


def test_temporal_leakage_is_the_one_finding_reported_with_full_confidence() -> None:
    """CONTEXT.md §27: "definitely leakage" is only allowed with deterministic
    evidence. Comparing two dates is deterministic evidence; a statistic is
    not, so every other detector caps its confidence below 1.0."""
    frame = _frame()
    cutoff = pd.to_datetime("2024-01-01") + pd.to_timedelta(range(len(frame)), unit="D")
    frame["decision_date"] = cutoff
    frame["activity_date"] = cutoff + pd.to_timedelta(10, unit="D")

    finding = TemporalLeakageDetector().run(_context(frame, "churn", "decision_date"))[0]
    assert finding.confidence == 1.0


def test_temporal_detector_ignores_dates_before_the_cutoff() -> None:
    """The case a naive "two date columns is suspicious" rule would fail."""
    frame = _frame()
    cutoff = pd.to_datetime("2024-06-01") + pd.to_timedelta(range(len(frame)), unit="D")
    frame["decision_date"] = cutoff
    frame["signup_date"] = cutoff - pd.to_timedelta(100, unit="D")

    assert TemporalLeakageDetector().run(_context(frame, "churn", "decision_date")) == []


def test_temporal_detector_reports_nothing_without_a_cutoff_column() -> None:
    """No cutoff means "information from the future" has no definition.

    Reporting nothing is correct. Guessing a cutoff would produce confident
    findings from an invented premise — the worst possible combination for a
    tool whose value is trustworthiness.
    """
    frame = _frame()
    frame["some_date"] = pd.to_datetime("2024-01-01") + pd.to_timedelta(range(len(frame)), unit="D")

    assert TemporalLeakageDetector().run(_context(frame, "churn")) == []


def test_temporal_detector_only_compares_rows_where_both_dates_exist() -> None:
    """Otherwise the violation rate would depend on missingness rather than
    on how much leakage there is."""
    frame = _frame()
    cutoff = pd.to_datetime("2024-01-01") + pd.to_timedelta(range(len(frame)), unit="D")
    frame["decision_date"] = cutoff
    later = cutoff + pd.to_timedelta(5, unit="D")
    # Only the first 100 rows have an activity date at all.
    frame["activity_date"] = later.where(pd.Series(range(len(frame))) < 100)

    finding = TemporalLeakageDetector().run(_context(frame, "churn", "decision_date"))[0]

    assert finding.detail["rows_compared"] == 100
    assert finding.detail["rows_after_cutoff"] == 100
    assert finding.detail["violation_rate"] == 1.0


# --- target duplicate ---------------------------------------------------------


def test_target_duplicate_detector_finds_a_re_encoded_target() -> None:
    """CONTEXT.md §27's first example: target `churn`, feature
    `churn_status`. Detected by information content, not by name."""
    frame = _frame()
    frame["churn_status"] = np.where(frame["churn"] == 1, "CHURNED", "ACTIVE")

    findings = TargetDuplicateDetector().run(_context(frame, "churn"))

    assert [f.column_name for f in findings] == ["churn_status"]
    assert findings[0].severity == "critical"


def test_target_duplicate_confidence_is_capped_below_certainty() -> None:
    """A perfect statistic is still a statistic. Only the temporal detector
    has evidence strong enough to claim 1.0."""
    frame = _frame()
    frame["churn_status"] = np.where(frame["churn"] == 1, "CHURNED", "ACTIVE")

    finding = TargetDuplicateDetector().run(_context(frame, "churn"))[0]
    assert finding.confidence is not None and finding.confidence <= 0.99


def test_target_duplicate_detector_survives_label_noise() -> None:
    """Real re-encodings are rarely perfect. A threshold tuned to an exact
    copy would miss every realistic instance of this defect."""
    frame = _frame(n=1000)
    noisy = frame["churn"].to_numpy().copy()
    rng = np.random.default_rng(5)
    flip = rng.uniform(size=len(frame)) < 0.03
    noisy[flip] = 1 - noisy[flip]
    frame["retention_flag"] = np.where(noisy == 1, "LOST", "KEPT")

    findings = TargetDuplicateDetector().run(_context(frame, "churn"))
    assert [f.column_name for f in findings] == ["retention_flag"]


def test_the_target_is_never_reported_as_leaking_into_itself() -> None:
    """The most embarrassing possible false positive, excluded once in
    `feature_names` rather than in each detector."""
    frame = _frame()
    findings = run_detectors(_context(frame, "churn"))
    assert all(f.column_name != "churn" for f in findings)


# --- identifier ---------------------------------------------------------------


def test_identifier_detector_flags_a_key_that_predicts_the_target() -> None:
    """CONTEXT.md §27: an identifier indirectly encoding the target. Here an
    early-acquisition cohort churns far more, so the key predicts the label
    with no causal link at all."""
    frame = _frame(n=1000)
    early = frame["customer_id"] <= 200
    boosted = frame["churn"].to_numpy().copy()
    boosted[early.to_numpy()] = 1
    frame["churn"] = boosted

    findings = IdentifierLeakageDetector().run(_context(frame, "churn"))

    assert [f.column_name for f in findings] == ["customer_id"]
    assert findings[0].severity == "warning"


def test_identifier_detector_ignores_an_innocent_key() -> None:
    """The common case, and the one that decides whether this detector is
    usable at all: almost every table has a primary key."""
    frame = _frame(n=1000, seed=9)
    assert IdentifierLeakageDetector().run(_context(frame, "churn")) == []


def test_identifier_threshold_is_relative_to_the_noise_floor() -> None:
    """A fixed threshold cannot be right across dataset sizes.

    The same association is meaningful on 5,000 rows and indistinguishable
    from chance on 50, so the detector compares against the estimator's own
    bias rather than a constant — and the finding records the floor it was
    judged against.
    """
    frame = _frame(n=1000)
    early = frame["customer_id"] <= 200
    boosted = frame["churn"].to_numpy().copy()
    boosted[early.to_numpy()] = 1
    frame["churn"] = boosted

    finding = IdentifierLeakageDetector().run(_context(frame, "churn"))[0]

    assert "noise_floor" in finding.detail
    assert finding.detail["normalised_mutual_information"] > finding.detail["noise_floor"] * 3


# --- the advisory catch-all ---------------------------------------------------


def test_high_association_detector_reports_info_not_warning() -> None:
    """Its measured precision on the suite is 0.5. A severity that overstated
    that is how users learn to ignore every finding."""
    frame = _frame(n=1000)
    rng = np.random.default_rng(4)
    score = np.where(
        frame["churn"] == 1,
        rng.integers(1, 4, size=len(frame)),
        rng.integers(4, 11, size=len(frame)),
    )
    noise = rng.uniform(size=len(frame)) < 0.35
    score[noise] = rng.integers(1, 11, size=int(noise.sum()))
    frame["exit_score"] = score

    findings = HighAssociationDetector().run(_context(frame, "churn"))

    assert findings, "expected the advisory detector to fire on a strongly associated column"
    assert all(f.severity == "info" for f in findings)
    assert all(f.detail["advisory"] is True for f in findings)


def test_a_column_already_explained_is_not_reported_twice() -> None:
    """Two findings for one defect make a findings panel worse, not more
    thorough. The temporal detector runs first and names the cause; the
    catch-all must stand down rather than add "also suspiciously predictive".
    """
    frame = _frame(n=600)
    cutoff = pd.to_datetime("2024-01-01") + pd.to_timedelta(range(len(frame)), unit="D")
    frame["decision_date"] = cutoff
    # A date that is both after the cutoff AND highly associated with churn.
    frame["activity_date"] = cutoff + pd.to_timedelta(
        np.where(frame["churn"] == 1, 30, -30), unit="D"
    )

    findings = run_detectors(_context(frame, "churn", "decision_date"))
    by_column = [f.code for f in findings if f.column_name == "activity_date"]

    assert "LEAKAGE_TEMPORAL" in by_column
    assert "LEAKAGE_HIGH_ASSOCIATION" not in by_column


def test_suppression_depends_on_detector_order() -> None:
    """The suppression is only sound because the sharp detectors run first.

    Asserted directly so that reordering DEFAULT_DETECTORS — which would
    silently invert which finding survives — breaks a test rather than
    quietly degrading the output.
    """
    codes = [detector.code for detector in DEFAULT_DETECTORS]
    assert codes.index("LEAKAGE_TEMPORAL") < codes.index("LEAKAGE_HIGH_ASSOCIATION")
    assert codes.index("LEAKAGE_TARGET_DUPLICATE") < codes.index("LEAKAGE_HIGH_ASSOCIATION")


# --- registry behaviour -------------------------------------------------------


def test_every_finding_carries_the_detector_version() -> None:
    frame = _frame()
    frame["churn_status"] = np.where(frame["churn"] == 1, "yes", "no")

    findings = run_detectors(_context(frame, "churn"))

    assert findings
    assert all(f.detector == "leakage" for f in findings)
    assert all(f.detector_version == DETECTOR_VERSION for f in findings)


def test_findings_come_back_in_a_deterministic_order() -> None:
    frame = _frame()
    frame["churn_status"] = np.where(frame["churn"] == 1, "yes", "no")
    context = _context(frame, "churn")

    first = [(f.code, f.column_name) for f in run_detectors(context)]
    second = [(f.code, f.column_name) for f in run_detectors(context)]

    assert first == second == sorted(first)


def test_a_detector_that_raises_is_not_swallowed() -> None:
    """A caught exception would surface as "no leakage found" — a clean bill
    of health produced by a crash, which is the single most dangerous wrong
    answer this system can give."""

    class Exploding:
        code = "BOOM"

        def run(self, context: LeakageContext) -> list[Finding]:
            raise RuntimeError("detector bug")

    with pytest.raises(RuntimeError, match="detector bug"):
        run_detectors(_context(_frame(), "churn"), detectors=(Exploding(),))


def test_a_clean_dataset_produces_no_critical_findings() -> None:
    """The precision case in miniature: random data with a primary key and no
    planted defect must not attract a critical finding."""
    frame = _frame(n=1500, seed=21)
    findings = run_detectors(_context(frame, "churn"))
    assert [f for f in findings if f.severity == "critical"] == []


def test_detectors_accept_a_spec_built_directly() -> None:
    """`LeakageContext` takes a ProblemSpec, not loose strings, so a caller
    cannot pass a target the profile never validated."""
    frame = _frame()
    spec = ProblemSpec(task_type="binary_classification", target="churn", time_column=None)
    context = LeakageContext(frame=frame, profile=profile_frame(frame).profile, spec=spec)

    assert run_detectors(context) is not None
