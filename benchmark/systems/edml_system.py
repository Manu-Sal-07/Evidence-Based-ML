"""edml itself, run through the same entry point as `edml audit`."""

from __future__ import annotations

import time
from pathlib import Path

from benchmark.score import Detection, Prediction

NAME = "edml"


def predict(notebook: Path, claimed_score: float | None = None) -> Prediction:
    del claimed_score  # edml runs the notebook itself; it is never told the score
    from app.audit.api import run_audit

    started = time.monotonic()
    try:
        result = run_audit(notebook, use_llm=False)
    except Exception as exc:  # a crash is a result, recorded and counted, never hidden
        return Prediction(
            case=notebook.stem,
            system=NAME,
            error=f"{type(exc).__name__}: {exc}"[:300],
            seconds=time.monotonic() - started,
        )
    detections = [
        Detection(intervention=str(f.intervention), level=f.status.value)  # type: ignore[arg-type]
        for f in result.findings
        if f.status.value in ("CONFIRMED", "SUSPECTED")
    ]
    return Prediction(
        case=notebook.stem,
        system=NAME,
        detections=detections,
        estimated_true_score=result.corrected_score,
        seconds=time.monotonic() - started,
    )
