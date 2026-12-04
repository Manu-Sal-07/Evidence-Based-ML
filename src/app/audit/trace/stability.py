"""The seed-stability rerun: is the claimed score a lucky seed?

The same target is run again with its integer `random_state`s shifted
(`hooks.install(seed_offset=...)`), and the spread of the claimed score across
runs is reported. The week-2 check "score unstable across seeds" reads it.

Spread is reported as measured. This module decides nothing: whether a spread
is large enough to matter is the verdict policy's job (week 3), against the
confidence intervals it computes.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from pydantic import BaseModel

from app.audit.trace.model import PipelineTrace
from app.audit.trace.runner import TraceRunner

#: Offsets 1 and 2, plus the baseline at 0, are the plan's "3 times".
DEFAULT_OFFSETS = (1, 2)


class StabilitySummary(BaseModel):
    offsets: list[int]
    scores: list[float]
    mean: float
    std: float
    spread: float
    #: Offsets whose run failed or scored nothing, so a thin sample is visible.
    skipped_offsets: list[int]


def run_with_seed_variation(
    runner: TraceRunner,
    target: Path,
    baseline: PipelineTrace,
    *,
    offsets: tuple[int, ...] = DEFAULT_OFFSETS,
) -> StabilitySummary | None:
    """Rerun `target` at each offset. None when the baseline has no claimed
    score or fewer than two runs produced one: a spread needs two points."""
    if baseline.claimed_score is None:
        return None
    used = [0]
    scores = [baseline.claimed_score.value]
    skipped: list[int] = []
    for offset in offsets:
        trace = runner.run(target, seed_offset=offset)
        # Reruns exist only for their score; their captures are never used.
        trace.discard_artifacts()
        if trace.ok and trace.claimed_score is not None:
            used.append(offset)
            scores.append(trace.claimed_score.value)
        else:
            skipped.append(offset)
    if len(scores) < 2:
        return None
    return StabilitySummary(
        offsets=used,
        scores=scores,
        mean=statistics.fmean(scores),
        std=statistics.stdev(scores),
        spread=max(scores) - min(scores),
        skipped_offsets=skipped,
    )
