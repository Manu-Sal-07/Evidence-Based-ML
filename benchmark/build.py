"""Generate the benchmark notebooks and their ground truth.

    uv run python -m benchmark.build            # all cases
    uv run python -m benchmark.build fit_bc_a   # some

Writes `benchmark/notebooks/<name>.ipynb` and `benchmark/truth.json`. The true score is
*computed* by running the corrected twin, never typed in. A case labelled as buggy whose bug
does not move the score by at least `min_inflation` is reported and left out of the truth
file: it would be a positive label the bug cannot justify.

This executes only our own case sources (like `tests/audit_fixtures/build_audit_fixtures.py`);
it is not the trace runner and never runs user code (ADR-016).
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from benchmark.cases import Case, build_cases

HERE = Path(__file__).parent
NOTEBOOKS = HERE / "notebooks"
TRUTH = HERE / "truth.json"


def _measure(name: str) -> dict[str, Any]:
    from audit_fixture_defs import notebook_json
    from build_audit_fixtures import _CLAIMED, code_cells_of, run_cells

    case = next(c for c in build_cases() if c.name == name)
    fixture = case.fixture
    _, stdout = run_cells(code_cells_of(notebook_json(fixture)))
    match = _CLAIMED.search(stdout)
    if match is None:
        raise RuntimeError(f"{name}: the notebook printed no 'ROC AUC: x' line")
    claimed = float(match.group(1))
    namespace, _ = run_cells([*fixture.setup_cells, fixture.corrected_code])
    true = float(namespace["TRUE_SCORE"])
    return {
        "name": name,
        "family": case.family,
        "expected": list(case.expected),
        "claimed_score": round(claimed, 4),
        "true_score": round(true, 4),
        "inflation": round(claimed - true, 4),
        "metric": "roc_auc",
        "min_inflation": case.min_inflation,
    }


def build(only: list[str] | None = None) -> list[dict[str, Any]]:
    from audit_fixture_defs import notebook_json

    cases: tuple[Case, ...] = tuple(c for c in build_cases() if not only or c.name in only)
    NOTEBOOKS.mkdir(exist_ok=True)
    for case in cases:
        (NOTEBOOKS / f"{case.name}.ipynb").write_text(
            json.dumps(notebook_json(case.fixture), indent=1) + "\n", encoding="utf-8"
        )
    with ProcessPoolExecutor(max_workers=4) as pool:
        return list(pool.map(_measure, [c.name for c in cases]))


def main(argv: list[str]) -> None:
    rows = build(argv or None)
    for r in rows:
        weak = bool(r["expected"]) and r["inflation"] < r["min_inflation"]
        flag = "  <-- bug does not inflate enough" if weak else ""
        print(
            f"{r['name']:<22} claimed={r['claimed_score']:.4f} true={r['true_score']:.4f} "
            f"inflation={r['inflation']:+.4f}{flag}"
        )
    if not argv:
        TRUTH.write_text(
            json.dumps({"corrected_score_tolerance": 0.02, "cases": rows}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "tests" / "audit_fixtures"))
    main(sys.argv[1:])
