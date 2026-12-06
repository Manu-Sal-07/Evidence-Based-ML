"""Baseline 2: Deepchecks' train/test validation suite on the split the notebook used.

Deepchecks looks at data, not at the pipeline, so it is handed what a user would hand it: the
notebook's own train and validation rows (the first fold of its cross-validation, or its
holdout), recovered from edml's capture. The capture is unpickled here, in the benchmark
process, because every notebook in this benchmark is our own generated code; that is the one
place ADR-015's "never unpickle in the parent" does not apply, and it applies to nothing else.

Mapping from a failed check to a flaw is fixed in advance and deliberately generous:

* "Train Test Samples Mix" failed -> DEDUPLICATE_THEN_SPLIT
* "Feature Label Correlation Change" failed -> DROP_COLUMN
* the drift checks failing are not mapped: drift is a symptom of many things, not a named flaw.

A failed condition is Deepchecks' strongest statement, so it is scored CONFIRMED. It cannot see
the order of preprocessing steps, so it has nothing to say about fit-before-split or
resample-before-split; that is a property of the tool, not of this mapping.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from benchmark.score import Detection, Prediction

NAME = "deepchecks"
TIMEOUT_SECONDS = 300


class HarnessMisconfigured(Exception):
    """This harness is wrong, so no case can produce a result.

    Raised past `predict`'s catch-all deliberately. A missing interpreter is not a finding
    about Deepchecks, and recording it per notebook gives a complete-looking score file in
    which Deepchecks appears to have missed all 33 cases: the scorer counts an errored case
    as no detection, so only `error_rate` separates that from a real miss. One loud failure
    before the first case is worth more than 33 quiet ones.
    """


FAILS = {
    "Train Test Samples Mix": "DEDUPLICATE_THEN_SPLIT",
    "Feature Label Correlation Change": "DROP_COLUMN",
}


def _first_split(notebook: Path) -> tuple[Any, Any]:
    """The notebook's own first train/validation frames, each with a `label` column."""
    import numpy as np
    import pandas as pd

    from app.audit.analysis.data_checks import plan_folds
    from app.audit.reconstruct.plan import build_plan
    from app.audit.reconstruct.replay import CaptureItems
    from app.audit.trace.runner import LocalTraceRunner

    trace = LocalTraceRunner().run(notebook)
    if not trace.ok or trace.artifact_dir is None:
        raise RuntimeError(f"the notebook did not run: {trace.error}")
    plan = build_plan(trace.events, trace.claimed_score)
    items = CaptureItems(Path(trace.artifact_dir))
    if plan.kind == "holdout":
        split = items.get(f"split:{plan.split_seq}")
        arrays = [items.data(fp) for fp in split["arrays"]]
        x, y = arrays[int(plan.x_index)], arrays[int(plan.y_index)]  # type: ignore[arg-type]
        stratify = items.data(split["stratify"]) if split.get("stratify") else None
        x = x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x))
        folds = plan_folds(plan, split, None, x, stratify, None)
    else:
        item = items.get(f"cv:{plan.split_seq}")
        x, y = items.data(item["x"]), items.data(item["y"])
        x = x if isinstance(x, pd.DataFrame) else pd.DataFrame(np.asarray(x))
        groups = items.data(item["groups"]) if item.get("groups") else None
        folds = plan_folds(plan, {}, item, x, y, groups)
    x = x.reset_index(drop=True)
    x.columns = [str(c) for c in x.columns]
    target = pd.Series(np.asarray(y).ravel(), name="label")
    train_idx, test_idx = folds[0]
    return (
        pd.concat(
            [
                x.iloc[train_idx].reset_index(drop=True),
                target.iloc[train_idx].reset_index(drop=True),
            ],
            axis=1,
        ),
        pd.concat(
            [x.iloc[test_idx].reset_index(drop=True), target.iloc[test_idx].reset_index(drop=True)],
            axis=1,
        ),
    )


def _interpreter() -> str:
    """The Deepchecks virtualenv's python, as an absolute path that exists."""
    python = os.environ.get("EDML_DEEPCHECKS_PYTHON")
    if not python:
        raise HarnessMisconfigured(
            "set EDML_DEEPCHECKS_PYTHON to the Deepchecks virtualenv's python "
            "(see benchmark/requirements-deepchecks.txt)"
        )
    try:
        # Absolute, because Windows CreateProcess rejects a relative path written with
        # forward slashes; resolving it here means either spelling works.
        return str(Path(python).resolve(strict=True))
    except OSError as exc:
        raise HarnessMisconfigured(
            f"EDML_DEEPCHECKS_PYTHON={python!r} does not name a file that exists "
            "(see benchmark/requirements-deepchecks.txt)"
        ) from exc


def _run_suite(train: Any, test: Any) -> list[dict[str, Any]]:
    python = _interpreter()
    with tempfile.TemporaryDirectory() as tmp:
        train.to_csv(Path(tmp) / "train.csv", index=False)
        test.to_csv(Path(tmp) / "test.csv", index=False)
        worker = Path(__file__).with_name("deepchecks_worker.py")
        done = subprocess.run(  # noqa: S603 - fixed argv: our own interpreter and script
            [python, str(worker), tmp],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    line = next((ln for ln in done.stdout.splitlines() if ln.startswith("RESULT:")), None)
    if done.returncode != 0 or line is None:
        raise RuntimeError(f"deepchecks failed: {(done.stderr or done.stdout)[-300:]}")
    rows: list[dict[str, Any]] = json.loads(line[len("RESULT:") :])
    return rows


def predict(notebook: Path, claimed_score: float | None = None) -> Prediction:
    del claimed_score  # it validates data; it has no notion of a reported score
    started = time.monotonic()
    try:
        train, test = _first_split(notebook)
        rows = _run_suite(train, test)
    except HarnessMisconfigured:
        raise  # not a result about Deepchecks; stop the run instead of recording 33 errors
    except Exception as exc:  # recorded and counted, never hidden
        return Prediction(
            case=notebook.stem,
            system=NAME,
            error=f"{type(exc).__name__}: {exc}"[:300],
            seconds=time.monotonic() - started,
        )
    return Prediction(
        case=notebook.stem,
        system=NAME,
        detections=detections_from(rows),
        seconds=time.monotonic() - started,
    )


def detections_from(rows: list[dict[str, Any]]) -> list[Detection]:
    seen: dict[str, Detection] = {}
    for row in rows:
        flaw = FAILS.get(row["header"])
        if flaw is not None and row["passed"] is False:
            seen[flaw] = Detection(intervention=flaw, level="CONFIRMED")
    return list(seen.values())
