"""Run one system over the benchmark and score it.

    uv run python -m benchmark.run edml                 # every case, resumable
    uv run python -m benchmark.run edml --cases a,b     # some cases
    uv run python -m benchmark.run edml --score-only    # re-score saved predictions
    uv run python -m benchmark.run frontier --label frontier-r2   # a repeat, kept separately

`--label` names the results folder without changing which system runs, so a nondeterministic
baseline can be repeated into `frontier-r2`, `frontier-r3`, ... and the spread reported by
`benchmark.spread`. ADR-020 requires that of any baseline that is not deterministic.

Predictions are cached one file per case under `benchmark/results/<system>/`, so a crash or an
interrupted run resumes instead of repeating an hour of cross-validation. Delete the folder to
start over. The system sees only the notebook path; the truth is read here, after, by `score`.
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from benchmark.score import Prediction, load_truth, score

HERE = Path(__file__).parent
SYSTEMS = {"edml": "benchmark.systems.edml_system"}


def load_predictions(system: str) -> list[Prediction]:
    folder = HERE / "results" / system
    return [
        Prediction.model_validate_json(p.read_text(encoding="utf-8"))
        for p in sorted(folder.glob("*.json"))
        if p.name != "_score.json"
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("system", choices=sorted({*SYSTEMS, "frontier", "deepchecks"}))
    parser.add_argument("--cases", default="")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="discard saved predictions first")
    parser.add_argument("--label", default="", help="results folder; defaults to the system name")
    args = parser.parse_args()

    truth = load_truth(HERE / "truth.json")
    wanted = {c for c in args.cases.split(",") if c}
    label = args.label or args.system
    folder = HERE / "results" / label
    if args.fresh and folder.exists():
        for old in folder.glob("*.json"):
            old.unlink()
    folder.mkdir(parents=True, exist_ok=True)

    if not args.score_only:
        module = importlib.import_module(
            SYSTEMS.get(args.system, f"benchmark.systems.{args.system}_system")
        )
        for t in truth:
            out = folder / f"{t.name}.json"
            if (wanted and t.name not in wanted) or out.exists():
                continue
            prediction = module.predict(
                HERE / "notebooks" / f"{t.name}.ipynb", claimed_score=t.claimed_score
            )
            out.write_text(prediction.model_dump_json(indent=1), encoding="utf-8")
            flags = [f"{d.intervention}:{d.level}" for d in prediction.detections]
            print(
                f"{t.name:<22} {prediction.seconds or 0:6.1f}s  {prediction.error or flags}",
                flush=True,
            )

    scored = score(truth, load_predictions(label))
    (folder / "_score.json").write_text(json.dumps(scored, indent=2), encoding="utf-8")
    for key, value in scored.items():
        if key not in ("per_family", "unplanted_confirmed"):
            print(f"{key:<26} {value}")
    print("unplanted CONFIRMED:", scored["unplanted_confirmed"])
    print("per family:", json.dumps(scored["per_family"]))


if __name__ == "__main__":
    main()
