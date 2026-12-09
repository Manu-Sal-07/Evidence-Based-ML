"""Spread of a nondeterministic system across repeated runs.

    uv run python -m benchmark.spread frontier

ADR-020's limits require this of any baseline that is not deterministic: "run it several times
and report the spread." A single run of a language model is one sample, and the week-6 gate
(ADR-021) turns on whether edml is at least equal to that baseline on confirmed findings -- a
comparison that means nothing without knowing how much the baseline moves on its own.

Reads `results/<system>` plus every `results/<system>-r*`, scores each independently with the
same pure scorer, and reports the range. It makes no claim about significance: 3 runs cannot
support one. It reports what varied, and which cases the system did not answer the same way
twice, which is the part a reader needs in order to distrust a single number.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmark.run import load_predictions
from benchmark.score import load_truth, score

HERE = Path(__file__).parent
METRICS = (
    "confirmed_recall",
    "confirmed_precision",
    "false_alarm_rate",
    "correction_error_median",
    "correction_bias_median",
    "optimistic_rate",
    "error_rate",
)


def run_folders(system: str) -> list[str]:
    """The canonical folder first, then the repeats, in name order."""
    results = HERE / "results"
    labels = [system] if (results / system).exists() else []
    return labels + sorted(
        p.name for p in results.glob(f"{system}-r*") if p.is_dir() and p.name != system
    )


def confirmed_by_case(label: str) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for p in load_predictions(label):
        if p.error is not None:
            continue
        out[p.case] = frozenset(d.intervention for d in p.detections if d.level == "CONFIRMED")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("system")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    labels = run_folders(args.system)
    if len(labels) < 2:
        print(f"only {len(labels)} run of {args.system}; a spread needs at least 2")
        return 1

    truth = load_truth(HERE / "truth.json")
    scores = {label: score(truth, load_predictions(label)) for label in labels}

    rows: dict[str, dict[str, float | None]] = {}
    for metric in METRICS:
        values = [s[metric] for s in scores.values() if s[metric] is not None]
        rows[metric] = {
            "min": min(values) if values else None,
            "median": statistics.median(values) if values else None,
            "max": max(values) if values else None,
            "range": (max(values) - min(values)) if values else None,
        }

    per_case = {label: confirmed_by_case(label) for label in labels}
    cases = sorted(set().union(*(set(c) for c in per_case.values())))
    unstable = [case for case in cases if len({per_case[lb].get(case) for lb in labels}) > 1]

    if args.json:
        print(json.dumps({"runs": labels, "metrics": rows, "unstable_cases": unstable}, indent=2))
        return 0

    print(f"{args.system}: {len(labels)} runs ({', '.join(labels)})\n")
    width = max(len(m) for m in METRICS)
    header = f"{'metric':<{width}}" + "".join(f"{lb[-4:]:>10}" for lb in labels)
    print(header + f"{'min':>10}{'max':>10}{'range':>10}")
    for metric in METRICS:
        line = f"{metric:<{width}}"
        for label in labels:
            v = scores[label][metric]
            line += f"{'--' if v is None else f'{v:.4f}':>10}"
        r = rows[metric]
        for key in ("min", "max", "range"):
            v = r[key]
            line += f"{'--' if v is None else f'{v:.4f}':>10}"
        print(line)

    print(f"\ncases answered identically in every run: {len(cases) - len(unstable)}/{len(cases)}")
    if unstable:
        print("cases that moved:")
        for case in unstable:
            answers = " | ".join(
                ",".join(sorted(per_case[lb].get(case) or ["(none)"])) for lb in labels
            )
            print(f"  {case:<20} {answers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
