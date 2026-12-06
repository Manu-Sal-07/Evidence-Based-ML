"""The regression gate: fail when a system's metrics are worse than recorded.

    uv run python -m benchmark.check edml            # compare saved predictions to baseline.json
    uv run python -m benchmark.check edml --record   # record the current scores as the baseline

`--record` is a deliberate act (a reviewed diff to `benchmark/baseline.json`), never something CI
does. The margin is wide on purpose: one flipped case out of ~24 moves a rate by about 0.04, and a
gate tighter than the benchmark's own resolution is a coin flip that trains people to ignore it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from benchmark.run import load_predictions
from benchmark.score import load_truth, regressions, score

HERE = Path(__file__).parent
BASELINE = HERE / "baseline.json"
MARGIN = 0.05
RECORDED = (
    "detection_recall",
    "confirmed_recall",
    "confirmed_precision",
    "false_alarm_rate",
    "correction_error_median",
    "error_rate",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("system")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()

    current = score(load_truth(HERE / "truth.json"), load_predictions(args.system))
    recorded = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}

    if args.record:
        recorded[args.system] = {k: current[k] for k in RECORDED}
        BASELINE.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
        print(f"recorded {args.system}: {recorded[args.system]}")
        return 0

    if args.system not in recorded:
        print(f"no recorded baseline for {args.system}; run with --record after review")
        return 1
    problems = regressions(current, recorded[args.system], MARGIN)
    for p in problems:
        print("REGRESSION", p)
    print("ok" if not problems else f"{len(problems)} regression(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
