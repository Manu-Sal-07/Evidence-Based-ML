"""The `TraceRunner` port and its local implementation (ADR-015, Rule 2).

A runner executes the user's notebook or script once under the hooks and
returns a `PipelineTrace`. The port has one method so the Docker runner
(`--docker`, code you did not write) is a drop-in: the rest of the audit
cannot tell which one produced the trace.

`LocalTraceRunner` is a *subprocess*, not a security boundary: it runs your own
code with your own privileges, which is the trust model stated for local mode.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Protocol

import psutil

from app.audit.trace.model import (
    PipelineTrace,
    identify_claimed_score,
    load_capture_index,
    load_events,
)
from app.audit.trace.notebook_runner import kill_process_tree, run_notebook


class TraceRunner(Protocol):
    def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace: ...


class LocalTraceRunner:
    def __init__(
        self, *, cell_timeout: int = 600, total_timeout: int = 1800, work_dir: Path | None = None
    ) -> None:
        self._work_dir = work_dir
        self._cell_timeout = cell_timeout
        self._total_timeout = total_timeout

    def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace:
        target = target.resolve()
        if target.suffix not in (".ipynb", ".py"):
            raise ValueError(f"cannot audit {target.name}: expected a .ipynb or .py file")
        # Not a context manager: the capture artifact in here is the input to
        # every later stage, so the caller owns the directory's lifetime.
        scratch = tempfile.mkdtemp(prefix="edml-trace-", dir=self._work_dir)
        trace_file = Path(scratch) / "trace.jsonl"
        started = time.perf_counter()
        if target.suffix == ".ipynb":
            runner = "local-notebook"
            outcome = run_notebook(
                target,
                trace_file,
                cell_timeout=self._cell_timeout,
                total_timeout=self._total_timeout,
                seed_offset=seed_offset,
            )
            ok, timed_out, error, stdout = (
                outcome.ok,
                outcome.timed_out,
                outcome.error,
                outcome.stdout,
            )
        elif target.suffix == ".py":
            runner = "local-script"
            ok, timed_out, error, stdout = self._run_script(target, trace_file, seed_offset)
        else:
            raise ValueError(f"cannot audit {target.name}: expected a .ipynb or .py file")
        events = load_events(trace_file)
        return PipelineTrace(
            runner=runner,  # type: ignore[arg-type]
            ok=ok,
            timed_out=timed_out,
            error=error,
            duration_seconds=round(time.perf_counter() - started, 2),
            events=events,
            stdout=stdout,
            claimed_score=identify_claimed_score(events, stdout),
            artifact_dir=scratch,
            capture=load_capture_index(Path(scratch)),
        )

    def _run_script(
        self, script: Path, trace_file: Path, seed_offset: int
    ) -> tuple[bool, bool, str | None, str]:
        # S603: executing the user's script is this class's purpose (ADR-016).
        process = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "app.audit.trace.script_runner",
                "--out",
                str(trace_file),
                "--seed-offset",
                str(seed_offset),
                str(script),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=script.parent,
        )
        try:
            stdout, stderr = process.communicate(timeout=self._total_timeout)
        except subprocess.TimeoutExpired:
            # Kill the whole tree first: killing only the parent would leave
            # joblib/multiprocessing children running, and `communicate()`
            # would then block on pipes those children still hold open.
            kill_process_tree(psutil.Process(process.pid))
            stdout, _ = process.communicate()
            return False, True, f"the total budget of {self._total_timeout}s was exhausted", stdout
        if process.returncode != 0:
            last = stderr.strip().splitlines()[-1] if stderr.strip() else "script failed"
            return False, False, last, stdout
        return True, False, None, stdout
