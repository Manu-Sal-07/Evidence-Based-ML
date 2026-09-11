"""Run every leakage detector over the labelled suite and print the report.

    uv run python scripts/evaluate_leakage_detectors.py
    uv run python scripts/evaluate_leakage_detectors.py --json

This is the measurement that sets the CI thresholds in
`tests/unit/test_leakage_evaluation.py`. The order matters and is the point:
**measure first, then gate slightly below what was measured.** Picking target
numbers up front and gating on those leaves only two outcomes when the first
run misses them — a permanently red build, or quietly lowering the bar — and
week 0 already established what a permanently red CI does to everyone's
attention.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from app.domain.problem_spec import validate_against_profile
from app.ml.evaluation import as_dict, format_report, predictions_from, score
from app.ml.leakage import DETECTOR_VERSION, LeakageContext, run_detectors
from app.ml.profiling import PROFILER_VERSION, profile_frame

_SUITE_PATH = Path(__file__).parent / "generate_leakage_suite.py"
_spec = importlib.util.spec_from_file_location("generate_leakage_suite", _SUITE_PATH)
assert _spec is not None and _spec.loader is not None
_suite_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _suite_module
_spec.loader.exec_module(_suite_module)


def evaluate() -> tuple[object, list[str]]:
    """Profile each dataset, run the detectors, score the predictions.

    The full pipeline on purpose — profile then detect — rather than handing
    the detectors a hand-built profile. The detectors read `identifier_rate`
    and `semantic_type` from the profile, so a suite that bypassed profiling
    would be testing them against inputs they never actually receive.
    """
    results = []
    problems: list[str] = []

    for dataset in _suite_module.build_suite():
        profile = profile_frame(dataset.frame).profile
        try:
            spec = validate_against_profile(
                task_type=dataset.task_type,
                target=dataset.target,
                time_column=dataset.time_column,
                profile=profile,
            )
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            # A suite dataset whose own spec does not validate is a bug in
            # the suite, and silently skipping it would inflate every score.
            problems.append(f"{dataset.name}: spec rejected — {exc}")
            continue

        findings = run_detectors(LeakageContext(frame=dataset.frame, profile=profile, spec=spec))
        results.append((dataset.name, predictions_from(findings), dataset.expected))

    return score(results), problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args()

    report, problems = evaluate()

    if args.json:
        print(
            json.dumps(
                {
                    "profiler_version": PROFILER_VERSION,
                    "detector_version": DETECTOR_VERSION,
                    "problems": problems,
                    **as_dict(report),  # type: ignore[arg-type]
                },
                indent=2,
            )
        )
    else:
        print(f"profiler {PROFILER_VERSION} · detectors {DETECTOR_VERSION}")
        print()
        print(format_report(report))  # type: ignore[arg-type]
        for problem in problems:
            print(f"\nSUITE PROBLEM: {problem}")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
