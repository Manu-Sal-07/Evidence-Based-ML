"""Generate the golden fixture notebooks and their ground truth.

    uv run python tests/audit_fixtures/build_audit_fixtures.py

Writes `notebooks/<name>.ipynb` and `truth.json`. Ground truth is *computed*
(by running each fixture's corrected cells), never typed in, so it cannot
drift from the notebooks without `test_audit_fixtures.py` noticing.

This is a developer tool and a test helper. It executes only the fixture
sources in this directory, which are our own code; it is not the trace runner
and never executes user code (ADR-016).
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from audit_fixture_defs import FIXTURES, Fixture, notebook_json  # noqa: E402

NOTEBOOK_DIR = HERE / "notebooks"
TRUTH_PATH = HERE / "truth.json"

_CLAIMED = re.compile(r"ROC AUC:\s*([0-9.]+)")


def run_cells(cells: tuple[str, ...] | list[str]) -> tuple[dict[str, Any], str]:
    """Execute cells top to bottom in one namespace; return it and stdout."""
    namespace: dict[str, Any] = {"__name__": "__fixture__"}
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for cell in cells:
            exec(compile(cell, "<fixture>", "exec"), namespace)  # noqa: S102
    return namespace, out.getvalue()


def code_cells_of(notebook: dict[str, Any]) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def measure(fixture: Fixture) -> dict[str, Any]:
    """Claimed (buggy) score from the notebook as written, true score from the
    corrected twin, both from a fresh interpreter namespace."""
    notebook = notebook_json(fixture)
    namespace, stdout = run_cells(code_cells_of(notebook))
    match = _CLAIMED.search(stdout)
    if match is None:  # pragma: no cover - a fixture bug, not a runtime state
        raise RuntimeError(f"{fixture.name}: notebook printed no 'ROC AUC: x' line")
    claimed = float(match.group(1))

    corrected_ns, _ = run_cells([*fixture.setup_cells, fixture.corrected_code])
    true_score = float(corrected_ns["TRUE_SCORE"])
    return {
        "name": fixture.name,
        "bug": fixture.bug,
        "expected_intervention": fixture.expected_intervention,
        "claimed_score": round(claimed, 4),
        "true_score": round(true_score, 4),
        "inflation": round(claimed - true_score, 4),
        "metric": "roc_auc",
    }


def build() -> dict[str, Any]:
    NOTEBOOK_DIR.mkdir(exist_ok=True)
    rows = []
    for fixture in FIXTURES:
        path = NOTEBOOK_DIR / f"{fixture.name}.ipynb"
        path.write_text(json.dumps(notebook_json(fixture), indent=1) + "\n", encoding="utf-8")
        rows.append(measure(fixture))
    truth = {"corrected_score_tolerance": 0.02, "fixtures": rows}
    TRUTH_PATH.write_text(json.dumps(truth, indent=2) + "\n", encoding="utf-8")
    return truth


if __name__ == "__main__":
    result = build()
    for row in result["fixtures"]:
        print(
            f"{row['name']:<22} claimed={row['claimed_score']:.4f} "
            f"true={row['true_score']:.4f} inflation={row['inflation']:+.4f}"
        )
