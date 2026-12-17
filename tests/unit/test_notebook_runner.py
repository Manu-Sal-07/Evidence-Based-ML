"""The notebook trace runner (ADR-015 Rule 3), on the platform it must work on.

These start real Jupyter kernels. They are the Windows spike's acceptance
tests: hook injection through a hidden cell, and a timeout that kills the
kernel's whole process tree rather than just the kernel.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import nbformat
import psutil
import pytest

from app.audit.trace.notebook_runner import run_notebook

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures"
SCORE = re.compile(r"ROC AUC:\s*([0-9.]+)")


def _write_notebook(path: Path, *cells: str) -> Path:
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(c) for c in cells]
    nbformat.write(nb, str(path))
    return path


def _events(trace: Path) -> list[dict]:
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line]
    return sorted((r for r in rows if r["seq"] >= 0), key=lambda r: r["seq"])


@pytest.mark.parametrize(
    "name",
    [
        "clean",
        "fit_before_split",
        "smote_before_split",
        "entity_overlap",
        "time_leak",
        "post_outcome_column",
    ],
)
def test_every_golden_fixture_runs_as_a_notebook_and_is_traced(name: str, tmp_path: Path) -> None:
    """Week 1's exit, notebook half: all six fixtures produce a trace, and the
    claimed score is readable from what the notebook printed."""
    trace = tmp_path / "trace.jsonl"

    result = run_notebook(
        FIXTURES / "notebooks" / f"{name}.ipynb", trace, cell_timeout=300, total_timeout=600
    )

    assert result.ok, result.error
    truth = json.loads((FIXTURES / "truth.json").read_text(encoding="utf-8"))
    recorded = next(r for r in truth["fixtures"] if r["name"] == name)
    printed = float(SCORE.search(result.stdout).group(1))  # type: ignore[union-attr]
    assert printed == pytest.approx(recorded["claimed_score"], abs=0.005)
    events = _events(trace)
    assert any(e["call"] == "fit" for e in events)


def test_the_users_notebook_file_is_never_modified(tmp_path: Path) -> None:
    """The hidden cell lives in an in-memory copy."""
    nb = _write_notebook(tmp_path / "nb.ipynb", "print('hello')")
    before = hashlib.sha256(nb.read_bytes()).hexdigest()

    result = run_notebook(nb, tmp_path / "t.jsonl", cell_timeout=60, total_timeout=120)

    assert result.ok and "hello" in result.stdout
    assert hashlib.sha256(nb.read_bytes()).hexdigest() == before


def test_a_failing_cell_reports_the_error_and_keeps_the_partial_trace(tmp_path: Path) -> None:
    nb = _write_notebook(
        tmp_path / "bad.ipynb",
        "from sklearn.linear_model import LogisticRegression\n"
        "import numpy as np\n"
        "LogisticRegression().fit(np.random.rand(20, 2), [0, 1] * 10)\n"
        "print('fitted')",
        "raise ValueError('after the fit')",
    )
    trace = tmp_path / "t.jsonl"

    result = run_notebook(nb, trace, cell_timeout=60, total_timeout=120)

    assert not result.ok and not result.timed_out
    assert result.error is not None and "ValueError" in result.error
    assert "fitted" in result.stdout
    assert any(e["call"] == "fit" and e["cls"] == "LogisticRegression" for e in _events(trace))


def test_the_total_budget_kills_the_kernel_and_its_children(tmp_path: Path) -> None:
    """The Windows-specific risk. The cell spawns a grandchild process and then
    sleeps. When the budget runs out, the grandchild must be dead too: on
    Windows, killing a parent does not kill its children."""
    child_pid_file = tmp_path / "child.pid"
    nb = _write_notebook(
        tmp_path / "slow.ipynb",
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
        "time.sleep(600)",
    )

    started = time.monotonic()
    result = run_notebook(nb, tmp_path / "t.jsonl", cell_timeout=900, total_timeout=8)
    elapsed = time.monotonic() - started

    assert result.timed_out and not result.ok
    assert elapsed < 60
    # The grandchild was really started (the pid file exists) and is now gone.
    child_pid = int(child_pid_file.read_text())
    assert not psutil.pid_exists(child_pid), "the kernel's child survived the timeout"


def test_a_single_slow_cell_trips_the_cell_timeout(tmp_path: Path) -> None:
    nb = _write_notebook(tmp_path / "cell.ipynb", "import time; time.sleep(600)")

    started = time.monotonic()
    result = run_notebook(nb, tmp_path / "t.jsonl", cell_timeout=5, total_timeout=600)

    assert result.timed_out
    assert time.monotonic() - started < 60


_FIT_THEN_HOLD_SHUTDOWN = (
    "import atexit, time\n"
    "import numpy as np\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "LogisticRegression().fit(np.random.rand(20, 2), [0, 1] * 10)\n"
    # Registered after the hooks' own handler, so it runs first at exit and holds the kernel
    # past jupyter_client's shutdown wait: the kernel is killed before atexit reaches ours.
    "atexit.register(time.sleep, 60)"
)


@pytest.mark.parametrize("fails", [False, True])
def test_the_capture_is_written_before_the_kernel_shuts_down(tmp_path: Path, fails: bool) -> None:
    # A real notebook's capture was lost: it was written only by atexit during shutdown.
    cells = [_FIT_THEN_HOLD_SHUTDOWN] + (["raise ValueError('late')"] if fails else [])
    nb = _write_notebook(tmp_path / "hold.ipynb", *cells)

    result = run_notebook(nb, tmp_path / "t.jsonl", cell_timeout=60, total_timeout=120)

    assert result.ok is not fails
    assert (tmp_path / "capture.pkl").is_file()
    assert (tmp_path / "capture_index.json").is_file()
