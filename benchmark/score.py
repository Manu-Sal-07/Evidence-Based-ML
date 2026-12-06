"""Scoring: system-agnostic, deterministic, no model anywhere.

Every system (edml, a frontier model, Deepchecks) is reduced to the same `Prediction`: which
interventions it flagged and how strongly, plus an optional estimate of the true score. This
file turns predictions and the ground truth into the metrics of `02 transition MVP plan.md`
(Benchmark). It is pure so it can be unit tested against hand-computed numbers.

Definitions, fixed before any system was run:

* detection recall: planted bugs flagged at all (CONFIRMED or SUSPECTED) / planted bugs.
* confirmed recall: planted bugs flagged CONFIRMED / planted bugs.
* confirmed precision: CONFIRMED flags that name a planted bug / all CONFIRMED flags, over every
  case including clean ones. A real-but-unplanted finding counts against precision here; those
  are listed separately (`unplanted`) so a human can review them rather than guess.
* false alarms: clean cases with at least one CONFIRMED flag / clean cases.
* correction error: median |estimate - true score| over buggy cases. A system that gives no
  estimate is scored as if it had accepted the claimed score, which is what a user gets from it.
* correction bias: median *signed* (estimate - true score), over buggy cases that actually
  produced an estimate. Positive means the system is still flattering the result. Unlike
  correction error it does not substitute the claimed score, because the fallback would measure
  our own convention rather than the system's judgement.
* optimistic rate: estimates strictly above the true score / estimates given. A system whose
  errors are noise sits near 0.5; one that only ever errs in the reassuring direction sits at 1.0.
* Neither is gated. Both are signed or two-sided quantities whose ideal value is in the middle,
  not at an extreme, so `regressions`' single "better direction" cannot express them: a system
  that became uniformly *pessimistic* would pass a lower-is-better gate while being just as wrong.
* A case that errored counts as no detection and no estimate. Errors are counted, not hidden.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

Level = Literal["CONFIRMED", "SUSPECTED"]
HIGHER_IS_BETTER = {
    "detection_recall",
    "confirmed_recall",
    "confirmed_precision",
    "estimate_rate",
}
LOWER_IS_BETTER = {"false_alarm_rate", "correction_error_median", "error_rate"}


class Detection(BaseModel):
    intervention: str
    level: Level


class Prediction(BaseModel):
    case: str
    system: str
    detections: list[Detection] = Field(default_factory=list)
    estimated_true_score: float | None = None
    seconds: float | None = None
    error: str | None = None


class Truth(BaseModel):
    name: str
    family: str
    expected: list[str]
    claimed_score: float
    true_score: float


def load_truth(path: Path) -> list[Truth]:
    rows = json.loads(path.read_text(encoding="utf-8"))["cases"]
    return [Truth.model_validate({k: r[k] for k in Truth.model_fields}) for r in rows]


def score(truth: list[Truth], predictions: list[Prediction]) -> dict[str, Any]:
    by_case = {p.case: p for p in predictions}
    planted = found = confirmed_found = 0
    confirmed_flags = confirmed_correct = 0
    clean = false_alarms = errors = estimates = 0
    corrections: list[float] = []
    signed: list[float] = []
    unplanted: list[dict[str, str]] = []
    times: list[float] = []

    for t in truth:
        p = by_case.get(t.name)
        if p is None or p.error is not None:
            errors += 1
        usable = p is not None and p.error is None
        detections = p.detections if usable and p is not None else []
        if p is not None and p.seconds is not None:
            times.append(p.seconds)

        for d in detections:
            if d.level == "CONFIRMED":
                confirmed_flags += 1
                if d.intervention in t.expected:
                    confirmed_correct += 1
                else:
                    unplanted.append({"case": t.name, "intervention": d.intervention})

        if not t.expected:
            clean += 1
            false_alarms += any(d.level == "CONFIRMED" for d in detections)
            continue

        for want in t.expected:
            planted += 1
            hits = [d for d in detections if d.intervention == want]
            found += bool(hits)
            confirmed_found += any(d.level == "CONFIRMED" for d in hits)

        estimate = p.estimated_true_score if usable and p is not None else None
        estimates += estimate is not None
        if estimate is not None:
            signed.append(estimate - t.true_score)
        corrections.append(
            abs((estimate if estimate is not None else t.claimed_score) - t.true_score)
        )

    buggy = len(truth) - clean
    return {
        "cases": len(truth),
        "buggy": buggy,
        "clean": clean,
        "detection_recall": _ratio(found, planted),
        "confirmed_recall": _ratio(confirmed_found, planted),
        "confirmed_precision": _ratio(confirmed_correct, confirmed_flags),
        "false_alarm_rate": _ratio(false_alarms, clean),
        "correction_error_median": statistics.median(corrections) if corrections else None,
        "estimate_rate": _ratio(estimates, buggy),
        "correction_bias_median": statistics.median(signed) if signed else None,
        "optimistic_rate": _ratio(sum(1 for s in signed if s > 0), len(signed)),
        "error_rate": _ratio(errors, len(truth)),
        "median_seconds": statistics.median(times) if times else None,
        "unplanted_confirmed": unplanted,
        "per_family": _per_family(truth, by_case),
    }


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else round(num / den, 4)


def _per_family(truth: list[Truth], by_case: dict[str, Prediction]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for t in truth:
        if not t.expected:
            continue
        row = out.setdefault(t.family, {"planted": 0, "detected": 0, "confirmed": 0})
        p = by_case.get(t.name)
        for want in t.expected:
            row["planted"] += 1
            hits = [
                d for d in (p.detections if p and p.error is None else []) if d.intervention == want
            ]
            row["detected"] += bool(hits)
            row["confirmed"] += any(d.level == "CONFIRMED" for d in hits)
    return out


def regressions(current: dict[str, Any], recorded: dict[str, Any], margin: float) -> list[str]:
    """Metrics that got worse than the recorded value by more than `margin` (gate at
    measured-minus-margin, as Phase 5 did: a gate set above what was measured is a coin flip)."""
    problems: list[str] = []
    for key in sorted(HIGHER_IS_BETTER | LOWER_IS_BETTER):
        now, before = current.get(key), recorded.get(key)
        if before is None:
            continue
        if now is None:
            problems.append(f"{key}: no value (recorded {before})")
        elif key in HIGHER_IS_BETTER and now < before - margin:
            problems.append(f"{key}: {now} < {before} - {margin}")
        elif key in LOWER_IS_BETTER and now > before + margin:
            problems.append(f"{key}: {now} > {before} + {margin}")
    return problems
