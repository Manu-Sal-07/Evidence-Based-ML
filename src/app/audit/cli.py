"""`edml audit PATH`: the command-line front end for `run_audit`.

Exit codes (so CI can block on 1): 0 trustworthy, 1 inflated, 2 unverifiable, 3 audit error.
`--docker` runs the notebook and the capture analysis in containers (ADR-015) — use it for
code you did not write. Without it the notebook runs as a subprocess on this machine, which
is a convenience for your own code, not a security boundary.

No stack trace is ever printed for an audit failure: a traceback from user code or an
unpickled object is untrusted text, and the report says what failed in one line instead.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from app.audit.analysis.runner import AnalysisRunner
from app.audit.api import run_audit
from app.audit.judge.verdict import AuditResult
from app.audit.llm.budget import TokenBudgetLLM
from app.audit.report.render import AUDIT_ERROR_EXIT, EXIT_CODES, render_json, write_all
from app.audit.trace.runner import TraceRunner
from app.domain.llm import LLMPort

#: Set by the composition root (`app.edml`), which is the only place allowed to import an LLM
#: adapter. This module is part of the audit core and may not (import-linter), so the adapter
#: is injected rather than imported.
LLM_FACTORY: Callable[[], LLMPort] | None = None

DEFAULT_LLM_BUDGET = 20_000

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="Audit an ML notebook's claimed score."
)


@app.callback()
def _root() -> None:
    """Keeps `audit` a named subcommand even while it is the only one."""


def _runners(
    docker: bool, root: Path | None = None
) -> tuple[TraceRunner | None, AnalysisRunner | None]:
    if not docker:
        return None, None
    from app.audit.environments import DEFAULT_IMAGE, DockerEnvironments, image_exists

    # Fail before running anything: a missing image used to surface as an UNVERIFIABLE verdict
    # that blamed the notebook ("container failed: Run 'docker run --help'").
    try:
        ready = image_exists(DEFAULT_IMAGE)
    except FileNotFoundError:
        typer.echo("error: --docker needs Docker, and the `docker` command was not found", err=True)
        raise typer.Exit(AUDIT_ERROR_EXIT) from None
    if not ready:
        typer.echo(
            f"error: the sandbox image {DEFAULT_IMAGE} is not available (Docker is not running, "
            "or the image was never built). Build it from the edml repository with:\n"
            f"  docker build -f deploy/trace.Dockerfile -t {DEFAULT_IMAGE} .",
            err=True,
        )
        raise typer.Exit(AUDIT_ERROR_EXIT)
    # One object, both roles: the analysis must run in the image the trace ran in (ADR-027).
    environments = DockerEnvironments(root=root)
    return environments, environments


def _entry_point(folder: Path, root: Path | None, docker: bool) -> tuple[Path, Path]:
    """A repository folder: the file that runs its pipeline, by ADR-035's fixed rule."""
    from app.audit.entry_points import find_entry_points, repository_files

    if not docker:
        typer.echo("error: auditing a folder needs --docker (ADR-033)", err=True)
        raise typer.Exit(AUDIT_ERROR_EXIT)
    root = root or folder
    entries = find_entry_points(repository_files(folder))
    if not entries:
        typer.echo(
            f"error: no file in {folder} runs a training pipeline when run on its own: the "
            "training is only called from a web endpoint, or from nothing. Name a file instead.",
            err=True,
        )
        raise typer.Exit(AUDIT_ERROR_EXIT)
    runnable = [e for e in entries if not e.needs_arguments]
    if not runnable:
        needs = "; ".join(f"{e.path} needs {', '.join(e.needs_arguments)}" for e in entries[:3])
        typer.echo(
            f"error: every entry point in {folder} needs command-line arguments ({needs}); "
            "edml never invents them. Name a file that runs on its own instead.",
            err=True,
        )
        raise typer.Exit(AUDIT_ERROR_EXIT)
    chosen, others = runnable[0], [e.path for e in entries if e is not runnable[0]]
    typer.echo(
        f"auditing {chosen.path} ({chosen.trains_via}; reaches {len(chosen.reaches)} file(s))"
        + (f"; other entry points: {', '.join(others[:5])}" if others else ""),
        err=True,
    )
    return root, folder / chosen.path


@app.command()
def audit(
    path: Annotated[
        Path,
        typer.Argument(
            exists=True,
            readable=True,
            help=".ipynb or .py; or a repository folder, whose entry point is found (ADR-035)",
        ),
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
    llm: Annotated[
        bool, typer.Option("--llm", help="Add model-written explanations (prose only)")
    ] = False,
    llm_budget: Annotated[
        int, typer.Option(min=1000, help="Token budget for the whole audit with --llm")
    ] = DEFAULT_LLM_BUDGET,
    root: Annotated[
        Path | None,
        typer.Option(
            "--root",
            exists=True,
            file_okay=False,
            help="Repository root; the sandbox sees a filtered copy (ADR-033, needs --docker)",
        ),
    ] = None,
    ask: Annotated[
        bool | None,
        typer.Option(
            "--ask/--no-ask",
            help="Ask about entity key and post-outcome columns (default: on a tty)",
        ),
    ] = None,
) -> None:
    """Trace the notebook, rerun with each suspected problem fixed, report the change."""
    if path.is_dir():
        root, path = _entry_point(path, root, docker)
    if path.suffix not in (".ipynb", ".py"):
        typer.echo(f"error: expected a .ipynb or .py file, got {path.name}", err=True)
        raise typer.Exit(AUDIT_ERROR_EXIT)
    if root is not None and not docker:
        typer.echo(
            "error: --root needs --docker: a repository is only mounted in the sandbox", err=True
        )
        raise typer.Exit(AUDIT_ERROR_EXIT)
    if root is not None and root.resolve() not in path.resolve().parents:
        typer.echo(f"error: {path} is not inside --root {root}", err=True)
        raise typer.Exit(AUDIT_ERROR_EXIT)
    tracer, analyst = _runners(docker, root)
    model: LLMPort | None = None
    if llm:
        if LLM_FACTORY is None:
            typer.echo(
                "error: --llm needs an LLM; run the `edml` command, not this module", err=True
            )
            raise typer.Exit(AUDIT_ERROR_EXIT)
        try:
            model = TokenBudgetLLM(LLM_FACTORY(), max_tokens=llm_budget)
        except Exception as exc:  # noqa: BLE001 - a config error is one line
            typer.echo(f"error: --llm is not configured ({exc})", err=True)
            raise typer.Exit(AUDIT_ERROR_EXIT) from None
    interactive = (sys.stdin.isatty() and not json_only) if ask is None else ask
    try:
        result = run_audit(
            path,
            trace_runner=tracer,
            analysis_runner=analyst,
            repeats=repeats,
            use_llm=llm,
            llm=model,
            interactive=interactive,
            ask=_ask if interactive else None,
        )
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


def _ask(question: dict[str, Any]) -> list[str] | None:
    if question.get("question") == "post_outcome_columns":
        return _ask_post_outcome(question)
    return _ask_entity(question)


def _ask_post_outcome(question: dict[str, Any]) -> list[str] | None:
    candidates = ", ".join(question.get("candidates", []))
    typer.echo(question.get("message", ""))
    answer = typer.prompt(
        f"Recorded after the outcome, comma-separated, of: {candidates} [Enter: none]",
        default="",
        show_default=False,
    )
    return [c.strip() for c in answer.split(",") if c.strip()] or None


def _ask_entity(question: dict[str, Any]) -> list[str] | None:
    inferred = ", ".join(question.get("inferred", []))
    typer.echo(question.get("message", ""))
    answer = typer.prompt(
        f"Entity column(s), comma-separated [Enter keeps: {inferred}]",
        default="",
        show_default=False,
    )
    chosen = [c.strip() for c in answer.split(",") if c.strip()]
    return chosen or None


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


@app.command()
def setup(
    legacy: Annotated[
        bool, typer.Option("--legacy/--no-legacy", help="Also build the 2021-23 era image")
    ] = True,
    wheels: Annotated[
        Path | None,
        typer.Option(
            "--wheels",
            exists=True,
            file_okay=False,
            help="Folder of Linux wheels, for a machine whose containers cannot reach PyPI",
        ),
    ] = None,
) -> None:
    """Build the sandbox images `--docker` runs in, from this installation of edml."""
    import shutil
    import subprocess
    import tempfile

    from app.audit.images import build_commands, build_context

    if shutil.which("docker") is None:
        typer.echo(
            "error: edml setup needs Docker, and the `docker` command was not found", err=True
        )
        raise typer.Exit(AUDIT_ERROR_EXIT)
    with tempfile.TemporaryDirectory(prefix="edml-build-") as scratch:
        context = build_context(Path(scratch) / "context", wheels)
        for command in build_commands(context, legacy=legacy):
            typer.echo(f"building {command[command.index('-t') + 1]} ...", err=True)
            if subprocess.run(command, check=False).returncode != 0:  # noqa: S603 - fixed argv
                typer.echo("error: the image build failed (see the output above)", err=True)
                raise typer.Exit(AUDIT_ERROR_EXIT)
    typer.echo("sandbox images ready: edml audit <notebook or folder> --docker")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
