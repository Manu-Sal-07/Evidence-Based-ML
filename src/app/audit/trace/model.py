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
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: A printed score is usually rounded; two printed digits is the loosest
#: rounding a person would call "the same number".
_PRINTED_TOLERANCE = 0.005
_NUMBER = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")


#: Metric arguments a replay may pass back, so a multiclass `roc_auc_score(..., multi_class=
#: "ovr")` is recomputed the way the user computed it. Allow-listed, scalar values only, and
#: checked both where they are recorded (in the sandbox) and where the plan is built (on the
#: host), because the trace is the untrusted container's output.
METRIC_KWARGS = ("multi_class", "average", "pos_label")


class ClaimedScore(BaseModel):
    value: float
    metric: str
    #: `printed`: matches a number the notebook printed (strong).
    #: `traced`: the last scored result in the trace, nothing printed matched (weak).
    source: Literal["printed", "traced"]
    #: Every other candidate, so a report can say "we picked X over Y, Z".
    alternatives: list[float] = Field(default_factory=list)


#: The index is a few KB for any real run; anything past this is hostile or broken.
MAX_INDEX_BYTES = 1_000_000


class CaptureItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    kind: Literal["data", "estimator", "cv", "split", "fold"]
    seq: int
    bytes: int | None = None
    #: Why this item could not be captured (not picklable, over size cap, ...).
    #: A step with an error is UNVERIFIABLE rather than guessed at.
    error: str | None = None


class CaptureIndex(BaseModel):
    """JSON description of `capture.pkl`. The parent reads *this*, never the
    pickle (ADR-015, Rule 1)."""

    model_config = ConfigDict(extra="ignore")

    version: int
    items: list[CaptureItem]
    subsampled: dict[str, int] = Field(default_factory=dict)
    dropped_for_size: int = 0


def load_capture_index(directory: Path) -> CaptureIndex | None:
    path = directory / "capture_index.json"
    try:
        if path.stat().st_size > MAX_INDEX_BYTES:
            return None
        return CaptureIndex.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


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
    #: Where `capture.pkl` lives. Only a sandbox may open it. None if the run
    #: wrote none (killed, or hooks never installed).
    artifact_dir: str | None = None
    capture: CaptureIndex | None = None
    #: Set only when the run fell back to another trace image (ADR-027): which one, and why.
    #: The judge copies it into the report's notes, so the reader always knows the result came
    #: from an older library stack and not the current one.
    environment_note: str | None = None

    def discard_artifacts(self) -> None:
        """Delete the run's working directory. The caller owns it: a trace is
        only useful to later stages while it exists."""
        if self.artifact_dir:
            shutil.rmtree(self.artifact_dir, ignore_errors=True)
            self.artifact_dir = None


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


@dataclass(frozen=True)
class FoldLoop:
    """A hand-written cross-validation loop: `for tr, va in splitter.split(X, y): ...`.

    `split` is the top-level `.split()` event; `scored` are the per-fold metric events on the
    validation folds, one per fold, in order; `mean` is what such a loop reports.
    """

    split: dict[str, Any]
    scored: tuple[dict[str, Any], ...]
    metric: str
    mean: float


def _n_folds(split: dict[str, Any]) -> int | None:
    params = split.get("params") or {}
    n_splits = params.get("n_splits")
    if not isinstance(n_splits, int) or n_splits < 2:
        return None
    n_repeats = params.get("n_repeats", 1)
    return n_splits * (n_repeats if isinstance(n_repeats, int) and n_repeats > 0 else 1)


def _is_validation_fold(rows: Any, n: int, n_splits: int) -> bool:
    """A validation fold holds about n/k rows (KFold and friends) or n/(k+1) (TimeSeriesSplit's
    default test size). A training fold does not, so per-fold *training* scores, which many
    loops print beside the validation ones, are not mistaken for the reported folds."""
    if not isinstance(rows, int):
        return False
    return any(abs(rows - n / d) <= 1 for d in (n_splits, n_splits + 1))


def fold_loops(events: list[dict[str, Any]]) -> list[FoldLoop]:
    """Every fold loop in the trace whose validation scores could all be found.

    Deterministic and strict on purpose: exactly one validation score per fold, of one metric,
    after the `.split()` call and before the next one. A loop that does not fit is simply not
    found, and the replay's fidelity check stays the final word on anything that is.
    """
    top = [e for e in events if e.get("depth") == 0]
    splits = [e for e in top if e.get("call") == "split"]
    loops: list[FoldLoop] = []
    for i, split in enumerate(splits):
        k = _n_folds(split)
        n = (split.get("x") or {}).get("rows")
        if k is None or not isinstance(n, int):
            continue
        n_splits = int((split.get("params") or {})["n_splits"])
        end = splits[i + 1]["seq"] if i + 1 < len(splits) else float("inf")
        by_metric: dict[str, list[dict[str, Any]]] = {}
        for e in top:
            if (
                split["seq"] < e["seq"] < end
                and e.get("metric")
                and isinstance(e.get("value"), int | float)
                and _is_validation_fold((e.get("y") or {}).get("rows"), n, n_splits)
            ):
                by_metric.setdefault(str(e["metric"]), []).append(e)
        for metric, scored in by_metric.items():
            if len(scored) == k:
                mean = sum(float(e["value"]) for e in scored) / k
                loops.append(FoldLoop(split, tuple(scored), metric, mean))
    return loops


def _candidates(events: list[dict[str, Any]]) -> list[tuple[float, str]]:
    return [(value, metric) for _, value, metric in _scored(events)]


def _scored(events: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    """Every top-level scored result as (position, value, metric), in run order."""
    return [(position, value, metric) for position, value, metric, _ in _scored_events(events)]


def _scored_events(events: list[dict[str, Any]]) -> list[tuple[float, float, str, dict[str, Any]]]:
    found: list[tuple[float, float, str, dict[str, Any]]] = []
    for event in events:
        if event.get("depth") != 0:
            continue
        if event.get("metric") and event.get("value") is not None:
            found.append((event["seq"], float(event["value"]), str(event["metric"]), event))
        elif event.get("call") == "fit" and isinstance(event.get("best_score_"), int | float):
            found.append((event["seq"], float(event["best_score_"]), "search:best_score_", event))
        elif event.get("call") in ("cross_val_score", "cross_validate"):
            scores = event.get("scores")
            if isinstance(scores, dict):
                scores = scores.get("test_score")
            if scores:
                scoring = event.get("scoring") or "score"
                found.append((event["seq"], sum(scores) / len(scores), f"cv:{scoring}", event))
    # A loop's mean ranks just after its last fold, so a printed mean beats a printed fold.
    for loop in fold_loops(events):
        found.append(
            (loop.scored[-1]["seq"] + 0.5, loop.mean, f"fold:{loop.metric}", loop.scored[-1])
        )
    return sorted(found, key=lambda f: f[0])


#: A mean over targets is claimed only from a number printed with at least this many decimals.
_MIN_MEAN_DECIMALS = 3


def target_means(events: list[dict[str, Any]]) -> list[tuple[float, float, str, tuple[float, ...]]]:
    """Means over one model per target: consecutive results of one metric, each scored on a
    *different* target over the *same* rows (distinct y fingerprints, equal row counts).

    Returns (rank, mean, "mean:<metric>", the values averaged) per qualifying window of two or
    more, ranked just after its last result, longer windows later. Scores inside a recognised
    fold loop are left out: folds have their own candidate, and distinct validation folds would
    otherwise pass the distinct-target test.
    """
    in_loops = {e["seq"] for loop in fold_loops(events) for e in _loop_span(events, loop)}
    rows: dict[str, list[tuple[float, float, str | None, Any]]] = {}
    for position, value, metric, event in _scored_events(events):
        if metric.startswith(("search:", "fold:")) or event["seq"] in in_loops:
            continue
        y = event.get("y") or {}
        rows.setdefault(metric, []).append((position, value, y.get("fp"), y.get("rows")))
    out: list[tuple[float, float, str, tuple[float, ...]]] = []
    for metric, run in rows.items():
        for end in range(1, len(run)):
            for start in range(end):
                window = run[start : end + 1]
                fps = [w[2] for w in window]
                if None in fps or len(set(fps)) != len(fps) or len({w[3] for w in window}) != 1:
                    continue
                values = tuple(w[1] for w in window)
                rank = window[-1][0] + 0.25 + len(window) * 1e-6
                out.append((rank, sum(values) / len(values), f"mean:{metric}", values))
    return out


def _loop_span(events: list[dict[str, Any]], loop: FoldLoop) -> list[dict[str, Any]]:
    last = loop.scored[-1]["seq"]
    return [e for e in events if loop.split["seq"] <= e.get("seq", -1) <= last]


def _printed_exactly(value: float, printed: list[str]) -> bool:
    """`value` rounds to a number the notebook printed, at the precision it was printed with.

    Stricter than `_PRINTED_TOLERANCE` on purpose: among dozens of printed fold scores, *some*
    window of results averages to within 0.005 of *some* printed number by chance.
    """
    for text in printed:
        decimals = len(text.split(".")[1])
        if decimals >= _MIN_MEAN_DECIMALS and abs(value - float(text)) <= 0.5 * 10**-decimals:
            return True
    return False


def identify_claimed_score(events: list[dict[str, Any]], stdout: str) -> ClaimedScore | None:
    """The claimed score is the scored result the user *reported*.

    Of everything scored at the top level of the run, prefer the last one whose
    value appears among the numbers the notebook printed. If none was printed,
    take the last scored result, marked weaker, because a number nobody
    displayed may not be the one being claimed.
    """
    scored = _scored(events)
    candidates = [(value, metric) for _, value, metric in scored]
    if not candidates:
        return None
    texts = _NUMBER.findall(stdout)
    printed = [float(m) for m in texts]
    # Means over targets compete only when printed exactly (see `_printed_exactly`).
    ranked = scored + [
        (rank, value, metric)
        for rank, value, metric, _ in target_means(events)
        if _printed_exactly(value, texts)
    ]
    for _, value, metric in sorted(ranked, key=lambda r: r[0], reverse=True):
        exact = metric.startswith("mean:")
        if exact or any(abs(value - p) <= _PRINTED_TOLERANCE for p in printed):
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
