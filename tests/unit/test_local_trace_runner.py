"""Week 1's exit criteria, end to end through the `TraceRunner` port:

    all 6 fixtures produce a `PipelineTrace` in both modes, and the claimed
    score is identified automatically in at least 5 of 6.

Asserted for all six, since the fixtures print their score one canonical way
and a miss on any of them is a bug worth seeing, not an allowed shortfall.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.audit.trace.runner import LocalTraceRunner

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures"
NAMES = [
    "clean",
    "fit_before_split",
    "smote_before_split",
    "entity_overlap",
    "time_leak",
    "post_outcome_column",
]
TRUTH = {
    r["name"]: r
    for r in json.loads((FIXTURES / "truth.json").read_text(encoding="utf-8"))["fixtures"]
}


def _as_script(name: str, dest: Path) -> Path:
    nb = json.loads((FIXTURES / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    dest.write_text(
        "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"),
        encoding="utf-8",
    )
    return dest


@pytest.mark.parametrize("name", NAMES)
def test_notebook_mode_traces_and_identifies_the_claimed_score(name: str) -> None:
    trace = LocalTraceRunner(cell_timeout=300, total_timeout=600).run(
        FIXTURES / "notebooks" / f"{name}.ipynb"
    )

    assert trace.ok, trace.error
    assert trace.runner == "local-notebook"
    assert trace.claimed_score is not None
    assert trace.claimed_score.value == pytest.approx(TRUTH[name]["claimed_score"], abs=0.005)


@pytest.mark.parametrize("name", NAMES)
def test_script_mode_traces_and_identifies_the_claimed_score(name: str, tmp_path: Path) -> None:
    trace = LocalTraceRunner(total_timeout=600).run(_as_script(name, tmp_path / f"{name}.py"))

    assert trace.ok, trace.error
    assert trace.runner == "local-script"
    assert trace.claimed_score is not None
    assert trace.claimed_score.value == pytest.approx(TRUTH[name]["claimed_score"], abs=0.005)


def test_the_claimed_score_comes_from_what_was_printed_when_it_can(tmp_path: Path) -> None:
    trace = LocalTraceRunner(total_timeout=600).run(_as_script("clean", tmp_path / "c.py"))

    assert trace.claimed_score is not None
    assert trace.claimed_score.source == "printed"
    assert trace.claimed_score.metric.startswith("cv:")


def test_a_failing_script_returns_a_trace_not_an_exception(tmp_path: Path) -> None:
    script = tmp_path / "bad.py"
    script.write_text("import sklearn\nraise RuntimeError('boom')\n", encoding="utf-8")

    trace = LocalTraceRunner(total_timeout=120).run(script)

    assert not trace.ok and not trace.timed_out
    assert trace.error is not None and "boom" in trace.error
    assert trace.claimed_score is None


def test_a_script_over_budget_is_killed_with_its_children(tmp_path: Path) -> None:
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(600)\n", encoding="utf-8")

    trace = LocalTraceRunner(total_timeout=5).run(script)

    assert trace.timed_out and not trace.ok
    assert trace.duration_seconds < 60


def test_an_unsupported_file_type_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "model.R"
    shutil.copy(FIXTURES / "truth.json", target)

    with pytest.raises(ValueError, match="expected a .ipynb or .py"):
        LocalTraceRunner().run(target)
