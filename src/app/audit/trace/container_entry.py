"""The process that runs *inside* the trace container (ADR-017).

    python -m app.audit.trace.container_entry --target notebook.ipynb

Reads the user's file from the read-only `/input` mount, runs it under the
hooks, and writes exactly two things to `/output`: `trace.jsonl` (written by
the hooks as the run proceeds) and `result.json` (the outcome). Nothing else
leaves the container, and nothing it writes is ever unpickled by the parent.

The target name is validated to a bare filename: the launcher passes it, but
this process does not trust its own argv to be free of path tricks.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from app.audit.trace.notebook_runner import run_notebook

INPUT_DIR = Path("/input")
OUTPUT_DIR = Path("/output")
RESULT_NAME = "result.json"
TRACE_NAME = "trace.jsonl"
#: A notebook that prints without limit must not fill the parent's memory.
MAX_STDOUT_CHARS = 1_000_000


#: Directories the image points libraries at, under the tmpfs. The image cannot create them:
#: the sandbox mounts a *fresh* tmpfs over /tmp, so anything baked in at build time is gone
#: by the time this process starts.
CACHE_DIR_VARS = ("MPLCONFIGDIR", "JUPYTER_RUNTIME_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR")


def _make_cache_dirs() -> None:
    """Create the cache directories the image's env vars name, before anything imports.

    Without this, matplotlib finds MPLCONFIGDIR missing and prints

        /tmp/mpl is not a writable directory
        Matplotlib created a temporary cache directory at /tmp/matplotlib-xxxx ...

    on **stdout**, and that stdout is what `identify_claimed_score` parses for the
    notebook's reported score. A library's warning in the channel we read a measurement
    from is a correctness problem, not cosmetics -- and the cost is paid again every run,
    because a throwaway cache dir rebuilds the font cache each time.

    Failure is ignored deliberately: a missing cache dir degrades to matplotlib's own
    fallback, while raising here would turn a warning into an unrunnable notebook.
    """
    for var in CACHE_DIR_VARS:
        path = os.environ.get(var)
        if not path:
            continue
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
        except OSError:
            continue


def _safe_name(raw: str) -> str:
    if raw != Path(raw).name or raw in ("", ".", ".."):
        raise SystemExit(f"target must be a bare filename, got {raw!r}")
    return raw


def _write_result(ok: bool, timed_out: bool, error: str | None, stdout: str) -> None:
    (OUTPUT_DIR / RESULT_NAME).write_text(
        json.dumps(
            {"ok": ok, "timed_out": timed_out, "error": error, "stdout": stdout[:MAX_STDOUT_CHARS]}
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.audit.trace.container_entry")
    parser.add_argument("--target", required=True)
    parser.add_argument("--total-timeout", type=int, default=1800)
    parser.add_argument("--cell-timeout", type=int, default=600)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args(argv)

    _make_cache_dirs()
    target = INPUT_DIR / _safe_name(args.target)
    trace = OUTPUT_DIR / TRACE_NAME
    if target.suffix == ".ipynb":
        outcome = run_notebook(
            target,
            trace,
            cell_timeout=args.cell_timeout,
            total_timeout=args.total_timeout,
            seed_offset=args.seed_offset,
        )
        _write_result(outcome.ok, outcome.timed_out, outcome.error, outcome.stdout)
        return 0
    if target.suffix == ".py":
        try:
            done = subprocess.run(  # noqa: S603 - running the user's script is the purpose
                [
                    sys.executable,
                    "-m",
                    "app.audit.trace.script_runner",
                    "--out",
                    str(trace),
                    "--seed-offset",
                    str(args.seed_offset),
                    str(target),
                ],
                capture_output=True,
                text=True,
                timeout=args.total_timeout,
                cwd=INPUT_DIR,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            _write_result(
                False, True, f"the total budget of {args.total_timeout}s was exhausted", partial
            )
            return 0
        error = None
        if done.returncode != 0:
            error = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "script failed"
        _write_result(done.returncode == 0, False, error, done.stdout)
        return 0
    raise SystemExit(f"unsupported target {target.name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
