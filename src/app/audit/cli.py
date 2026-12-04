"""`edml audit PATH`: the command-line front end for `run_audit`.

Exit codes (so CI can block on 1): 0 trustworthy, 1 inflated, 2 unverifiable, 3 audit error.
`--docker` runs the notebook and the capture analysis in containers (ADR-015) — use it for
code you did not write. Without it the notebook runs as a subprocess on this machine, which
is a convenience for your own code, not a security boundary.

No stack trace is ever printed for an audit failure: a traceback from user code or an
unpickled object is untrusted text, and the report says what failed in one line instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from app.audit.analysis.runner import AnalysisRunner
from app.audit.api import run_audit
from app.audit.judge.verdict import AuditResult
from app.audit.report.render import AUDIT_ERROR_EXIT, EXIT_CODES, render_json, write_all
from app.audit.trace.runner import TraceRunner

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Audit an ML notebook's claimed score."
)


@app.callback()
def _root() -> None:
    """Keeps `audit` a named subcommand even while it is the only one."""


def _runners(docker: bool) -> tuple[TraceRunner | None, AnalysisRunner | None]:
    if not docker:
        return None, None
    from app.audit.analysis.runner import DockerAnalysisRunner
    from app.audit.trace.docker_runner import DockerTraceRunner

    return DockerTraceRunner(), DockerAnalysisRunner()


@app.command()
def audit(
    path: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True, help=".ipynb or .py")
    ],
    docker: Annotated[
        bool, typer.Option("--docker", help="Run in containers (for code you did not write)")
    ] = False,
    out: Annotated[Path, typer.Option("--out", help="Directory for the report files")] = Path(),
    json_only: Annotated[
        bool, typer.Option("--json", help="Print the result as JSON and write no files")
    ] = False,
    repeats: Annotated[
        int, typer.Option(min=2, max=50, help="Paired repeats per intervention")
    ] = 10,
) -> None:
    """Trace the notebook, rerun with each suspected problem fixed, report the change."""
    if path.suffix not in (".ipynb", ".py"):
        typer.echo(f"error: expected a .ipynb or .py file, got {path.name}", err=True)
        raise typer.Exit(AUDIT_ERROR_EXIT)
    tracer, analyst = _runners(docker)
    try:
        result = run_audit(path, trace_runner=tracer, analysis_runner=analyst, repeats=repeats)
    except Exception as exc:  # noqa: BLE001 - one line, never a traceback from untrusted code
        typer.echo(
            f"error: the audit could not complete ({type(exc).__name__}: {str(exc)[:200]})",
            err=True,
        )
        raise typer.Exit(AUDIT_ERROR_EXIT) from None

    if json_only:
        typer.echo(render_json(result, path.name))
    else:
        write_all(result, path, out)
        _summary(result, out)
    raise typer.Exit(EXIT_CODES[result.verdict])


def _summary(result: AuditResult, out: Path) -> None:
    typer.echo(f"Verdict: {result.verdict.value}")
    if result.claimed_score is not None:
        corrected = "n/a" if result.corrected_score is None else f"{result.corrected_score:.4f}"
        typer.echo(f"Claimed {result.claimed_score:.4f} -> corrected {corrected}")
    for f in result.findings[:5]:
        drop = "" if f.measured_drop is None else f" (drop {f.measured_drop:+.3f})"
        typer.echo(f"  [{f.status.value}] {f.intervention}{drop}")
    for note in result.notes:
        typer.echo(f"  note: {note}")
    if result.pipeline is None or result.pipeline.final is None:
        undescribed = result.pipeline.undescribed if result.pipeline else []
        typer.echo(
            f"  note: no reference pipeline written (cannot describe: {undescribed or 'unknown'})"
        )
    typer.echo(f"Report written to {out.resolve()}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
