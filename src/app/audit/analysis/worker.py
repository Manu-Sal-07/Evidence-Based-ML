"""The analysis worker: the one process that opens a capture artifact.

    python -m app.audit.analysis.worker --dir CAPTURE_DIR --request req.json --out result.json

Locally this is a subprocess of the CLI; with `--docker` it is the trace
container with this module as its entry point (ADR-017). Either way it reads a
JSON request, does work that needs the unpickled objects, and writes **JSON
only**. The parent never sees an object.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from app.audit.analysis.describe import describe
from app.audit.analysis.interventions import intervene
from app.audit.analysis.models import DescribeRequest, InterveneRequest, ReplayRequest
from app.audit.reconstruct.replay import replay


def main(argv: list[str] | None = None) -> int:
    # A capture may pickle a class from the repository's own `app` package (ADR-035 follow-up).
    from app.audit.trace.repository_app import merge_repository_app

    merge_repository_app()
    parser = argparse.ArgumentParser(prog="python -m app.audit.analysis.worker")
    parser.add_argument("--op", choices=["replay", "intervene", "describe"], default="replay")
    parser.add_argument("--dir", type=Path, required=True, help="directory holding capture.pkl")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    text = args.request.read_text(encoding="utf-8")
    if args.op == "describe":
        args.out.write_text(
            describe(args.dir, DescribeRequest.model_validate_json(text)).model_dump_json(),
            encoding="utf-8",
        )
        return 0
    if args.op == "intervene":
        args.out.write_text(
            intervene(args.dir, InterveneRequest.model_validate_json(text)).model_dump_json(),
            encoding="utf-8",
        )
        return 0
    request = ReplayRequest.model_validate_json(text)
    result = replay(
        args.dir,
        request.plan,
        request.tolerance,
        data_checks=request.data_checks,
        entity_columns=request.entity_columns,
    )
    args.out.write_text(result.model_dump_json(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
