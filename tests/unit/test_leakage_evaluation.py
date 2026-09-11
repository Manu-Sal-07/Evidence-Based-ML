"""The detection-quality regression gate.

This is the test `00 scope and plan.md` §3.4 is arguing for: it turns "the
leakage detectors seem to work" into a number CI can fail on.

**Every threshold here was measured first and then set below what was
measured.** That ordering is the point. Picking targets up front and gating on
those leaves two outcomes when the first run misses them — a permanently red
build, or quietly lowering the bar — and week 0 already established what a
permanently red CI does to everyone's attention.

Measured baseline, profiler 1.1.0 / detectors 1.0.0, 12 datasets:

    code                          precision  recall
    LEAKAGE_TEMPORAL                  1.000   1.000
    LEAKAGE_TARGET_DUPLICATE          1.000   1.000
    LEAKAGE_IDENTIFIER                1.000   1.000
    LEAKAGE_HIGH_ASSOCIATION          0.500   1.000
    ALL                               0.857   1.000

The margins below are deliberately generous for the sharp detectors (which
have room to spare) and tight on recall (where a regression is leakage that
ships). Reproduce with:

    uv run python scripts/evaluate_leakage_detectors.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from app.ml.evaluation import format_report

_RUNNER_PATH = Path(__file__).parents[2] / "scripts" / "evaluate_leakage_detectors.py"
_spec = importlib.util.spec_from_file_location("evaluate_leakage_detectors", _RUNNER_PATH)
assert _spec is not None and _spec.loader is not None
_runner = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _runner
_spec.loader.exec_module(_runner)


# (code, minimum precision, minimum recall). Measured values are in the module
# docstring; these sit below them by an explicit margin.
_GATES = [
    ("LEAKAGE_TEMPORAL", 0.95, 0.95),
    ("LEAKAGE_TARGET_DUPLICATE", 0.90, 0.90),
    ("LEAKAGE_IDENTIFIER", 0.90, 0.90),
    # The advisory catch-all. Its measured precision is 0.5 and the reason is
    # documented at its threshold in ml/leakage.py: mutual information cannot
    # separate a leaky feature scoring 0.36 from an honest one scoring 0.50.
    # Gating it at 0.40 accepts that limit rather than pretending it away —
    # and gating recall at 0.80 still catches a regression that breaks it.
    ("LEAKAGE_HIGH_ASSOCIATION", 0.40, 0.80),
]

_MIN_OVERALL_PRECISION = 0.80
_MIN_OVERALL_RECALL = 0.90


@pytest.fixture(scope="module")
def report():
    evaluation, problems = _runner.evaluate()
    # A suite dataset whose own ProblemSpec fails validation would be silently
    # skipped by the runner and would inflate every score, so it fails here.
    assert not problems, f"the evaluation suite itself is broken: {problems}"
    return evaluation


def test_suite_has_both_leaky_and_clean_datasets(report) -> None:
    """A suite of only leaky datasets measures recall and nothing else.

    A detector that answered "leakage" for every input would score perfect
    recall on such a suite. The clean half is what makes precision mean
    anything, so its presence is asserted rather than assumed.
    """
    suite = _runner._suite_module.build_suite()
    leaky = [d for d in suite if d.expected]
    clean = [d for d in suite if not d.expected]

    assert len(leaky) >= 5, "too few positive cases to measure recall"
    assert len(clean) >= 5, "too few negative cases to measure precision"
    assert report.datasets_evaluated == len(suite)


@pytest.mark.parametrize(("code", "min_precision", "min_recall"), _GATES)
def test_detector_meets_its_measured_baseline(
    report, code: str, min_precision: float, min_recall: float
) -> None:
    score = report.per_code.get(code)
    assert score is not None, f"{code} produced no predictions and no expectations at all"

    assert score.recall >= min_recall, (
        f"{code} recall regressed to {score.recall:.3f} (gate {min_recall}) — "
        f"{score.false_negatives} planted defect(s) missed.\n\n{format_report(report)}"
    )
    assert score.precision >= min_precision, (
        f"{code} precision regressed to {score.precision:.3f} (gate {min_precision}) — "
        f"{score.false_positives} false positive(s).\n\n{format_report(report)}"
    )


def test_overall_precision_and_recall(report) -> None:
    overall = report.overall
    assert overall.recall >= _MIN_OVERALL_RECALL, format_report(report)
    assert overall.precision >= _MIN_OVERALL_PRECISION, format_report(report)


def test_no_planted_leakage_is_missed(report) -> None:
    """Recall is the asymmetric one, so it gets its own explicit assertion.

    A false negative is leakage that ships: a model deployed on a feature
    that will not exist at inference time, which is the exact failure this
    product exists to prevent. A false positive is cheaper per incident. So
    the suite is allowed to carry false positives and is not allowed to carry
    misses.
    """
    missed = {
        code: score.false_negatives
        for code, score in report.per_code.items()
        if score.false_negatives
    }
    assert not missed, f"planted leakage went undetected: {missed}\n\n{format_report(report)}"


def test_only_advisory_findings_fire_on_clean_datasets(report) -> None:
    """A clean dataset may attract an `info` finding, never a `critical` one.

    This is the invariant that keeps the product trustworthy. Users learn
    which severities to believe, and a `critical` on a dataset with nothing
    wrong is what teaches them to believe none of them. The advisory
    catch-all is allowed to be noisy precisely because it announces itself as
    advisory.
    """
    non_advisory = [
        (dataset, code, column)
        for dataset, (code, column) in report.false_positives_on_clean
        if code != "LEAKAGE_HIGH_ASSOCIATION"
    ]
    assert not non_advisory, (
        "a non-advisory detector fired on a dataset with no planted leakage: "
        f"{non_advisory}\n\n{format_report(report)}"
    )
