"""The trace as data, and the one inference made directly from it: which
number the user is *claiming*.

Pure functions over plain values: no sklearn, no I/O beyond reading a JSON
lines file. The event dictionaries are exactly what `hooks.py` writes; they
are typed properly in week 2, when reconstruction starts depending on their
fields.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

#: A printed score is usually rounded; two printed digits is the loosest
#: rounding a person would call "the same number".
_PRINTED_TOLERANCE = 0.005
_NUMBER = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")


class ClaimedScore(BaseModel):
    value: float
    metric: str
    #: `printed`: matches a number the notebook printed (strong).
    #: `traced`: the last scored result in the trace, nothing printed matched (weak).
    source: Literal["printed", "traced"]
    #: Every other candidate, so a report can say "we picked X over Y, Z".
    alternatives: list[float] = Field(default_factory=list)


class PipelineTrace(BaseModel):
    """What one traced run produced. `claimed_score` is None when nothing in
    the run was scored; the CLI then asks the user rather than guessing."""

    runner: Literal["local-script", "local-notebook", "docker"]
    ok: bool
    timed_out: bool = False
    error: str | None = None
    duration_seconds: float
    events: list[dict[str, Any]]
    stdout: str = ""
    claimed_score: ClaimedScore | None = None


def load_events(path: Path) -> list[dict[str, Any]]:
    """Read a trace file, tolerating a torn last line from a killed process,
    and return events in the order their calls *started* (`seq`)."""
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a run killed mid-write leaves one partial line
    return sorted((e for e in events if e.get("seq", -1) >= 0), key=lambda e: e["seq"])


def _candidates(events: list[dict[str, Any]]) -> list[tuple[float, str]]:
    found: list[tuple[float, str]] = []
    for event in events:
        if event.get("depth") != 0:
            continue
        if event.get("metric") and event.get("value") is not None:
            found.append((float(event["value"]), str(event["metric"])))
        elif event.get("call") in ("cross_val_score", "cross_validate"):
            scores = event.get("scores")
            if isinstance(scores, dict):
                scores = scores.get("test_score")
            if scores:
                scoring = event.get("scoring") or "score"
                found.append((sum(scores) / len(scores), f"cv:{scoring}"))
    return found


def identify_claimed_score(events: list[dict[str, Any]], stdout: str) -> ClaimedScore | None:
    """The claimed score is the scored result the user *reported*.

    Of everything scored at the top level of the run, prefer the last one whose
    value appears among the numbers the notebook printed. If none was printed,
    take the last scored result, marked weaker, because a number nobody
    displayed may not be the one being claimed.
    """
    candidates = _candidates(events)
    if not candidates:
        return None
    printed = [float(m) for m in _NUMBER.findall(stdout)]
    for value, metric in reversed(candidates):
        if any(abs(value - p) <= _PRINTED_TOLERANCE for p in printed):
            return ClaimedScore(
                value=value,
                metric=metric,
                source="printed",
                alternatives=[v for v, _ in candidates if v != value],
            )
    value, metric = candidates[-1]
    return ClaimedScore(
        value=value,
        metric=metric,
        source="traced",
        alternatives=[v for v, _ in candidates[:-1]],
    )
