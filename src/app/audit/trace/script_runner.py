"""Run a user's script under the trace hooks.

    python -m app.audit.trace.script_runner --out trace.jsonl script.py [script args]

The hooks are installed *before* the script runs, so the script's own
`from sklearn... import ...` lines bind the patched functions. The script then
runs with `runpy.run_path` as `__main__`, so `if __name__ == "__main__":`
blocks behave exactly as they would under `python script.py`.

This is the entry point ADR-015 Rule 3 specifies for scripts. It is the only
thing in the audit core, along with the notebook runner, that executes user
code (ADR-016); the process it runs in is the process that gets killed on
timeout.
"""

from __future__ import annotations

import argparse
import os
import runpy
import sys
from pathlib import Path


def run(script: Path, out: Path, script_args: list[str], seed_offset: int = 0) -> None:
    # Headless: a plot call must not open a window and block the run.
    os.environ.setdefault("MPLBACKEND", "Agg")
    from app.audit.trace import hooks

    hooks.install(out, seed_offset=seed_offset)
    sys.argv = [str(script), *script_args]
    # `python script.py` puts the script's directory first on sys.path so that
    # sibling imports work; run_path does not, so do it explicitly.
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        hooks.finalize()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.audit.trace.script_runner")
    parser.add_argument("--out", type=Path, required=True, help="trace file (JSON lines)")
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("script", type=Path)
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    run(args.script.resolve(), args.out, args.script_args, args.seed_offset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
