"""The Skeptic: checks and the verdict policy, tested apart from each other.

Two suites, deliberately: one builds a `SkepticContext` from literal evidence
payloads and checks what each check reports; the other feeds `decide_verdict`
literal `SkepticFinding` lists with no `SkepticContext` at all. The split
mirrors the module's own claim — "the policy reads `list[SkepticFinding]` and
nothing else" — by making that claim impossible to fake in a test.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest

from app.domain.entities import Evidence
from app.domain.plan_spec import PlanSpec
from app.domain.skeptic import (
    ComparisonCheck,
    DatasetProblemsCheck,
    DegenerateScoreCheck,
    LeakageResidualCheck,
    MetricAppropriatenessCheck,
    SkepticContext,
    SkepticFinding,
    StatisticalSignificanceCheck,
    ValidationStrategyCheck,
    VarianceCheck,
    decide_verdict,
    run_checks,
)

# --- fixtures ---------------------------------------------------------------

_INVESTIGATION_ID = uuid4()


def _plan(
    *,
    feature_columns: list[str] | None = None,
    metrics: list[str] | None = None,
    primary_metric: str = "pr_auc",
    strategy: str = "stratified_kfold",
) -> PlanSpec:
    return PlanSpec.model_validate(
        {
            "task_type": "binary_classification",
            "target": "churn",
            "feature_columns": feature_columns or ["tenure", "charges"],
            "validation": {"strategy": strategy, "n_splits": 5},
            "model": {"model_key": "logistic_regression"},
            "metrics": metrics if metrics is not None else [primary_metric],
            "primary_metric": primary_metric,
        }
    )


def _evidence(kind: str, payload: dict[str, Any]) -> Evidence:
    return Evidence(
        id=uuid4(),
        investigation_id=_INVESTIGATION_ID,
        project_id=uuid4(),
        kind=kind,
        payload=payload,
        derivation_key=f"{kind}:{uuid4()}",
        tool="evidence_deriver",
        tool_version="1.0.0",
        parameters={},
        created_at=datetime.now(UTC),
    )


def _comparison(
    *,
    better: bool = True,
    metric: str = "pr_auc",
    signed_delta: float = 0.1,
    signed_delta_stdev: float = 0.01,
    per_fold_signed_delta: list[float] | None = None,
    pairing: str = "by_fold_index",
) -> Evidence:
    return _evidence(
        "MODEL_COMPARISON",
        {
            "metric": metric,
            "candidate_scored_better": better,
            "signed_delta": signed_delta,
            "signed_delta_stdev": signed_delta_stdev,
            "per_fold_signed_delta": per_fold_signed_delta
            if per_fold_signed_delta is not None
            else [signed_delta] * 5,
            "pairing": pairing,
            "paired": pairing == "by_fold_index",
        },
    )


def _performance(*, metric: str = "pr_auc", mean: float = 0.83, stdev: float = 0.02) -> Evidence:
    return _evidence(
        "MODEL_PERFORMANCE",
        {
            "metrics": {
                metric: {"mean": mean, "stdev": stdev, "min": mean, "max": mean, "n_folds": 5}
            }
        },
    )


def _profile(
    *, minority_class_share: float | None = 0.5, duplicate_row_rate: float = 0.0
) -> Evidence:
    return _evidence(
        "DATASET_PROFILE",
        {"minority_class_share": minority_class_share, "duplicate_row_rate": duplicate_row_rate},
    )


def _leakage(*, column: str, severity: str = "warning", code: str = "HIGH_ASSOCIATION") -> Evidence:
    return _evidence("LEAKAGE_SIGNAL", {"column": column, "severity": severity, "code": code})


def _context(**overrides: Any) -> SkepticContext:
    defaults: dict[str, Any] = {
        "investigation_id": _INVESTIGATION_ID,
        "plan": _plan(),
        "time_column": None,
        "comparison": _comparison(),
        "candidate_performance": _performance(),
        "baseline_performance": _performance(mean=0.5, stdev=0.0),
        "leakage_signals": (),
        "profile": _profile(),
    }
    defaults.update(overrides)
    return SkepticContext(**defaults)


# --- ComparisonCheck ----------------------------------------------------------


def test_no_comparison_is_critical() -> None:
    findings = ComparisonCheck().run(_context(comparison=None))
    assert [f.code for f in findings] == ["NO_COMPARISON"]
    assert findings[0].severity == "critical"


def test_a_beating_candidate_is_reported_as_info() -> None:
    findings = ComparisonCheck().run(_context(comparison=_comparison(better=True)))
    codes = {f.code for f in findings}
    assert "CANDIDATE_OUTPERFORMED_BASELINE" in codes
    assert (
        next(f for f in findings if f.code == "CANDIDATE_OUTPERFORMED_BASELINE").severity == "info"
    )


def test_an_unpaired_comparison_is_flagged() -> None:
    findings = ComparisonCheck().run(_context(comparison=_comparison(pairing="validation_differs")))
    assert any(f.code == "COMPARISON_NOT_PAIRED" and f.severity == "warning" for f in findings)


def test_a_paired_comparison_is_not_flagged() -> None:
    findings = ComparisonCheck().run(_context(comparison=_comparison(pairing="by_fold_index")))
    assert not any(f.code == "COMPARISON_NOT_PAIRED" for f in findings)


# --- StatisticalSignificanceCheck ---------------------------------------------


def test_significance_not_computable_without_pairing() -> None:
    findings = StatisticalSignificanceCheck().run(
        _context(comparison=_comparison(pairing="validation_differs"))
    )
    assert [f.code for f in findings] == ["SIGNIFICANCE_NOT_COMPUTABLE"]
    assert findings[0].severity == "info"


def test_significance_not_computable_with_no_comparison() -> None:
    assert StatisticalSignificanceCheck().run(_context(comparison=None)) == []


def test_a_consistent_effect_is_reported_significant() -> None:
    comparison = _comparison(per_fold_signed_delta=[0.10, 0.11, 0.09, 0.105, 0.095])
    findings = StatisticalSignificanceCheck().run(_context(comparison=comparison))
    assert [f.code for f in findings] == ["STATISTICALLY_SIGNIFICANT_DIFFERENCE"]
    assert findings[0].detail["p_value"] < 0.05


def test_a_noisy_effect_is_reported_not_significant() -> None:
    """The exact shape of CONTEXT.md §35's own example: a real but noisy delta."""
    comparison = _comparison(per_fold_signed_delta=[0.20, -0.15, 0.30, -0.25, 0.18])
    findings = StatisticalSignificanceCheck().run(_context(comparison=comparison))
    assert [f.code for f in findings] == ["NOT_STATISTICALLY_SIGNIFICANT"]
    assert findings[0].severity == "warning"
    assert findings[0].detail["p_value"] >= 0.05


# --- VarianceCheck --------------------------------------------------------


def test_high_paired_variance_is_flagged() -> None:
    comparison = _comparison(signed_delta=0.05, signed_delta_stdev=0.08)
    findings = VarianceCheck().run(_context(comparison=comparison))
    assert any(f.code == "HIGH_FOLD_VARIANCE" for f in findings)


def test_low_paired_variance_is_not_flagged() -> None:
    comparison = _comparison(signed_delta=0.10, signed_delta_stdev=0.01)
    findings = VarianceCheck().run(_context(comparison=comparison))
    assert not any(f.code == "HIGH_FOLD_VARIANCE" for f in findings)


def test_high_candidate_own_variance_is_flagged_independent_of_pairing() -> None:
    performance = _performance(mean=0.4, stdev=0.3)
    findings = VarianceCheck().run(
        _context(
            comparison=_comparison(pairing="validation_differs"), candidate_performance=performance
        )
    )
    assert any(f.code == "HIGH_CANDIDATE_VARIANCE" for f in findings)


# --- LeakageResidualCheck ------------------------------------------------


def test_a_warning_leak_on_a_used_column_is_flagged() -> None:
    findings = LeakageResidualCheck().run(
        _context(
            plan=_plan(feature_columns=["tenure", "suspect_col"]),
            leakage_signals=(_leakage(column="suspect_col", severity="warning"),),
        )
    )
    assert [f.code for f in findings] == ["UNRESOLVED_LEAKAGE_SIGNAL"]
    assert findings[0].severity == "warning"


def test_a_leak_on_an_unused_column_is_not_flagged() -> None:
    findings = LeakageResidualCheck().run(
        _context(
            plan=_plan(feature_columns=["tenure", "charges"]),
            leakage_signals=(_leakage(column="not_a_feature", severity="warning"),),
        )
    )
    assert findings == []


def test_a_critical_leak_that_somehow_reached_execution_is_critical() -> None:
    """Defense-in-depth: should never fire given `plan_validation.py`'s gate."""
    findings = LeakageResidualCheck().run(
        _context(
            plan=_plan(feature_columns=["leaked_col"]),
            leakage_signals=(_leakage(column="leaked_col", severity="critical"),),
        )
    )
    assert [f.code for f in findings] == ["UNRESOLVED_CRITICAL_LEAKAGE"]
    assert findings[0].severity == "critical"


# --- MetricAppropriatenessCheck -------------------------------------------


def test_a_fragile_secondary_metric_on_an_imbalanced_target_is_flagged() -> None:
    findings = MetricAppropriatenessCheck().run(
        _context(
            plan=_plan(metrics=["pr_auc", "accuracy"], primary_metric="pr_auc"),
            profile=_profile(minority_class_share=0.03),
        )
    )
    assert [f.code for f in findings] == ["FRAGILE_METRIC_REPORTED"]
    assert findings[0].detail["metric"] == "accuracy"


def test_no_flag_when_the_target_is_balanced() -> None:
    findings = MetricAppropriatenessCheck().run(
        _context(
            plan=_plan(metrics=["pr_auc", "accuracy"]),
            profile=_profile(minority_class_share=0.5),
        )
    )
    assert findings == []


def test_no_flag_when_the_balance_is_unmeasurable() -> None:
    findings = MetricAppropriatenessCheck().run(
        _context(
            plan=_plan(metrics=["pr_auc", "accuracy"]),
            profile=_profile(minority_class_share=None),
        )
    )
    assert findings == []


# --- ValidationStrategyCheck -----------------------------------------------


def test_random_split_on_temporal_data_is_critical() -> None:
    findings = ValidationStrategyCheck().run(
        _context(plan=_plan(strategy="stratified_kfold"), time_column="signup_date")
    )
    assert [f.code for f in findings] == ["TEMPORAL_DATA_RANDOMLY_SPLIT"]
    assert findings[0].severity == "critical"


def test_random_split_without_a_time_column_is_fine() -> None:
    findings = ValidationStrategyCheck().run(
        _context(plan=_plan(strategy="stratified_kfold"), time_column=None)
    )
    assert findings == []


# --- DegenerateScoreCheck ---------------------------------------------------


def test_a_near_perfect_score_is_flagged() -> None:
    findings = DegenerateScoreCheck().run(
        _context(candidate_performance=_performance(mean=0.999, stdev=0.001))
    )
    assert [f.code for f in findings] == ["SUSPICIOUSLY_PERFECT_SCORE"]


def test_an_ordinary_score_is_not_flagged() -> None:
    findings = DegenerateScoreCheck().run(_context(candidate_performance=_performance(mean=0.83)))
    assert findings == []


# --- DatasetProblemsCheck ----------------------------------------------------


def test_high_duplicate_rate_is_flagged() -> None:
    findings = DatasetProblemsCheck().run(_context(profile=_profile(duplicate_row_rate=0.20)))
    assert [f.code for f in findings] == ["HIGH_DUPLICATE_ROW_RATE"]


def test_low_duplicate_rate_is_not_flagged() -> None:
    findings = DatasetProblemsCheck().run(_context(profile=_profile(duplicate_row_rate=0.001)))
    assert findings == []


# --- run_checks: a raising check is never swallowed ---------------------------


def test_a_raising_check_propagates_rather_than_being_silently_dropped() -> None:
    class ExplodingCheck:
        code = "exploding"

        def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_checks(_context(), checks=(ExplodingCheck(),))


def test_run_checks_is_deterministically_ordered() -> None:
    first = run_checks(_context())
    second = run_checks(_context())
    assert [f.code for f in first] == [f.code for f in second]


# --- decide_verdict: pure function of findings, exhaustively --------------------


def _finding(code: str, severity: str = "info") -> SkepticFinding:
    return SkepticFinding(
        check="x",
        code=code,
        severity=severity,
        message=code,  # type: ignore[arg-type]
    )


def test_no_findings_at_all_is_unsupported() -> None:
    """A candidate that beat the baseline needs `CANDIDATE_OUTPERFORMED_BASELINE`
    among its findings to be judged `better` at all; an empty list has none."""
    assert decide_verdict([]) == "UNSUPPORTED"


def test_beat_the_baseline_and_significant_and_clean_is_supported() -> None:
    findings = [
        _finding("CANDIDATE_OUTPERFORMED_BASELINE"),
        _finding("STATISTICALLY_SIGNIFICANT_DIFFERENCE"),
    ]
    assert decide_verdict(findings) == "SUPPORTED"


def test_beat_the_baseline_significant_but_with_a_caution_is_weakly_supported() -> None:
    findings = [
        _finding("CANDIDATE_OUTPERFORMED_BASELINE"),
        _finding("STATISTICALLY_SIGNIFICANT_DIFFERENCE"),
        _finding("UNRESOLVED_LEAKAGE_SIGNAL", severity="warning"),
    ]
    assert decide_verdict(findings) == "WEAKLY_SUPPORTED"


def test_beat_the_baseline_but_not_significant_is_unsupported() -> None:
    """CONTEXT.md §35's own worked example, read literally: a real positive
    delta that does not clear significance is UNSUPPORTED, not WEAKLY_SUPPORTED."""
    findings = [
        _finding("CANDIDATE_OUTPERFORMED_BASELINE"),
        _finding("NOT_STATISTICALLY_SIGNIFICANT", "warning"),
    ]
    assert decide_verdict(findings) == "UNSUPPORTED"


def test_beat_the_baseline_but_significance_uncomputable_is_unsupported() -> None:
    findings = [
        _finding("CANDIDATE_OUTPERFORMED_BASELINE"),
        _finding("SIGNIFICANCE_NOT_COMPUTABLE"),
    ]
    assert decide_verdict(findings) == "UNSUPPORTED"


def test_lost_to_the_baseline_and_significant_is_contradicted() -> None:
    findings = [
        _finding("CANDIDATE_DID_NOT_OUTPERFORM_BASELINE"),
        _finding("STATISTICALLY_SIGNIFICANT_DIFFERENCE"),
    ]
    assert decide_verdict(findings) == "CONTRADICTED"


def test_lost_to_the_baseline_but_not_significant_is_unsupported() -> None:
    findings = [
        _finding("CANDIDATE_DID_NOT_OUTPERFORM_BASELINE"),
        _finding("NOT_STATISTICALLY_SIGNIFICANT", "warning"),
    ]
    assert decide_verdict(findings) == "UNSUPPORTED"


def test_any_critical_finding_overrides_a_significant_win() -> None:
    """A broken evaluation proves nothing, however good the number looks."""
    findings = [
        _finding("CANDIDATE_OUTPERFORMED_BASELINE"),
        _finding("STATISTICALLY_SIGNIFICANT_DIFFERENCE"),
        _finding("UNRESOLVED_CRITICAL_LEAKAGE", severity="critical"),
    ]
    assert decide_verdict(findings) == "UNSUPPORTED"


def test_no_comparison_at_all_is_unsupported() -> None:
    assert decide_verdict([_finding("NO_COMPARISON", severity="critical")]) == "UNSUPPORTED"


@pytest.mark.parametrize(
    ("better", "significant", "warning", "expected"),
    [
        (True, True, False, "SUPPORTED"),
        (True, True, True, "WEAKLY_SUPPORTED"),
        (True, False, False, "UNSUPPORTED"),
        (True, False, True, "UNSUPPORTED"),
        (False, True, False, "CONTRADICTED"),
        (False, True, True, "CONTRADICTED"),
        (False, False, False, "UNSUPPORTED"),
        (False, False, True, "UNSUPPORTED"),
    ],
)
def test_the_full_decision_table(
    better: bool, significant: bool, warning: bool, expected: str
) -> None:
    """Every reachable combination of direction x significance x an extra
    caution, exhaustively — the table the module's own docstring describes in
    prose, pinned down as assertions."""
    findings = [
        _finding(
            "CANDIDATE_OUTPERFORMED_BASELINE" if better else "CANDIDATE_DID_NOT_OUTPERFORM_BASELINE"
        ),
        _finding(
            "STATISTICALLY_SIGNIFICANT_DIFFERENCE"
            if significant
            else "NOT_STATISTICALLY_SIGNIFICANT",
            "info" if significant else "warning",
        ),
    ]
    if warning:
        findings.append(_finding("HIGH_DUPLICATE_ROW_RATE", severity="warning"))
    assert decide_verdict(findings) == expected
