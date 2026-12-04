"""Jupyter integration: `%load_ext app.audit.magic`, then `%audit`.

    %audit                 audit the code you have run in this session
    %audit path/to.ipynb   audit a file instead
    %audit --docker        run it in a container (for code you did not write)

**What `%audit` does with no path, stated plainly:** it writes the code cells you have already
run in this kernel (in execution order, magics and the `%audit` line itself removed) to a
temporary script and audits that script in a fresh process. It does not reach into your live
kernel, so it cannot see state you created interactively and never ran as a cell, and it
**re-executes your cells** (anything slow or side-effecting runs again). The cell that gives
your score has to print it (or compute a metric the hooks can see), the same as for the CLI.

The audit is the same `run_audit` the CLI uses, with no LLM and no questions asked.
"""

from __future__ import annotations

import re
import shlex
import tempfile
from pathlib import Path
from typing import Any

from app.audit.api import run_audit
from app.audit.report.render import render_markdown

_MAGIC_LINE = re.compile(r"^\s*(%|!|\?)")
_SELF = re.compile(r"^\s*%+audit\b|^\s*get_ipython\(\)\.run_line_magic\(['\"]audit")


def session_script(cells: list[str]) -> str:
    """Executed cells -> one script. Line magics and shell escapes cannot run outside IPython,
    and the `%audit` line must not audit itself, so those lines are dropped."""
    kept: list[str] = []
    for cell in cells:
        lines = [
            ln for ln in cell.splitlines() if not _MAGIC_LINE.match(ln) and not _SELF.match(ln)
        ]
        if any(ln.strip() for ln in lines):
            kept.append("\n".join(lines))
    return "\n\n".join(kept) + "\n"


def _parse(line: str) -> tuple[str | None, bool]:
    docker = False
    path: str | None = None
    for arg in shlex.split(line):
        if arg == "--docker":
            docker = True
        elif arg.startswith("--"):
            raise ValueError(f"unknown option {arg!r}")
        else:
            path = arg
    return path, docker


def audit_magic(shell: Any, line: str = "") -> Any:
    """The body of `%audit`, separated from IPython registration so it can be tested."""
    from IPython.display import Markdown

    path, docker = _parse(line)
    tracer = analyst = None
    if docker:
        from app.audit.analysis.runner import DockerAnalysisRunner
        from app.audit.trace.docker_runner import DockerTraceRunner

        tracer, analyst = DockerTraceRunner(), DockerAnalysisRunner()
    with tempfile.TemporaryDirectory(prefix="edml-magic-") as scratch:
        if path is None:
            cells = list(shell.user_ns.get("In", []))[1:]  # In[0] is empty
            target = Path(scratch) / "session.py"
            target.write_text(session_script(cells), encoding="utf-8")
        else:
            target = Path(path)
        result = run_audit(target, trace_runner=tracer, analysis_runner=analyst)
        return Markdown(render_markdown(result, target.name if path else "this session"))


def load_ipython_extension(ipython: Any) -> None:
    def _audit(line: str = "") -> Any:
        return audit_magic(ipython, line)

    ipython.register_magic_function(_audit, magic_kind="line", magic_name="audit")
