"""Audit the fetched notebooks in Docker, and emit what a human needs to verify each finding.

    uv run python -m realworld.audit               # every auditable case
    uv run python -m realworld.audit --only id1,id2

**Docker is not optional here and there is no flag to turn it off.** The semi-synthetic
benchmark runs notebooks this repository generated, so a local subprocess was a defensible
trade. These notebooks are strangers' code: ADR-015 and ADR-016 say user code runs only inside
the trace container, and a `--local` escape hatch would exist purely to be used in a hurry.

What it writes, per case, is deliberately more than a verdict. Week 6 requires every CONFIRMED
finding to be *manually verified*, so the record carries the claimed score, the measured
corrected score, the intervention, and the per-repeat numbers behind it -- enough for a reviewer
to disagree. A verdict alone would be a tool asking to be trusted, which is the posture this
project exists to argue against.
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

from realworld.manifest import NotebookCase, load

HERE = Path(__file__).parent
RESULTS = HERE / "results"


#: The default 2048 MB (ADR-005) was measured against the six golden fixtures, which are
#: hundreds of rows. A real notebook can be MNIST-scale: handson-ml3-03-classification trains
#: several classifiers over 70000x784 floats (~440 MB of data alone) plus the trace hooks'
#: own captured clones of each fitted estimator for the fidelity replay, and died with "the
#: kernel died" at the default limit -- after reaching its claimed score, so it was memory,
#: not a notebook defect. Real notebooks get a higher ceiling; CPU and process limits are
#: unchanged, so this does not relax the isolation, only the memory budget for public code
#: that genuinely uses larger data than the fixtures do.
_REALWORLD_MEMORY_MB = 4096
#: The default 900s total budget (ADR-005) is also fixture-scale. The same MNIST notebook
#: ran to 904.5s and was cut off by this budget, not by anything wrong with it -- after memory
#: was no longer the blocker. Real notebooks get more wall-clock for the same reason they get
#: more memory: they are doing more work than a fixture, not doing something wrong.
_REALWORLD_TOTAL_TIMEOUT = 3600
_REALWORLD_CELL_TIMEOUT = 1800


def _runners(root: Path | None = None) -> dict[str, Any]:
    """Docker runners only. Imported late so `--help` works without Docker installed.

    A fresh `DockerEnvironments` per case: it remembers the image the first trace chose
    (ADR-027), and that choice belongs to one notebook.
    """
    from app.audit.environments import DockerEnvironments
    from app.audit.trace.docker_runner import TraceLimits

    environments = DockerEnvironments(
        limits=TraceLimits(
            memory_mb=_REALWORLD_MEMORY_MB,
            total_timeout=_REALWORLD_TOTAL_TIMEOUT,
            cell_timeout=_REALWORLD_CELL_TIMEOUT,
        ),
        analysis_memory_mb=_REALWORLD_MEMORY_MB,
        root=root,  # ADR-033: a repository snapshot instead of the file's folder
    )
    return {"trace_runner": environments, "analysis_runner": environments}


def audit_one(case: NotebookCase, *, repeats: int) -> dict[str, Any]:
    """Run the audit. A crash is recorded, never raised: one unrunnable notebook out of 30 is
    data about real notebooks, not a reason to lose the other 29."""
    from app.audit.api import run_audit

    started = time.monotonic()
    record: dict[str, Any] = {
        "id": case.id,
        "page_url": case.page_url,
        "author": case.author,
        "licence": case.licence,
        "sha256": case.sha256,
    }
    try:
        result = run_audit(case.path, repeats=repeats, **_runners())
    except Exception as exc:  # noqa: BLE001 - a stranger's notebook may fail in any way at all
        record["error"] = f"{type(exc).__name__}: {exc}"[:500]
        record["traceback_tail"] = traceback.format_exc()[-1500:]
        record["seconds"] = round(time.monotonic() - started, 1)
        return record
    record["seconds"] = round(time.monotonic() - started, 1)
    # AuditResult is a Pydantic model (audit/judge/verdict.py), so dump it whole. The record keeps
    # verdict, claimed_score, corrected_score and every Finding with the per-repeat numbers and
    # confidence interval behind it, because Week 6 requires a human to be able to disagree with a
    # CONFIRMED finding rather than accept a verdict.
    record["result"] = result.model_dump(mode="json")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma-separated case ids")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    manifest = load()
    wanted = {c for c in args.only.split(",") if c}
    cases = [c for c in manifest.auditable() if not wanted or c.id in wanted]

    for case, reason in manifest.skipped():
        print(f"{case.id:<28} SKIPPED  {reason}")
    if not cases:
        print("nothing auditable: pin at least one self-contained notebook first")
        return 1

    RESULTS.mkdir(parents=True, exist_ok=True)
    for case in cases:
        out = RESULTS / f"{case.id}.json"
        if out.exists():
            print(f"{case.id:<28} cached")
            continue
        if not case.path.exists():
            print(f"{case.id:<28} MISSING  run `python -m realworld.fetch` first")
            continue
        record = audit_one(case, repeats=args.repeats)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"{case.id:<28} {record['seconds']:>7.1f}s  {record.get('error') or 'done'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
