"""Structural checks: what the *order of calls* in the trace says.

Pure functions over `PipelineTrace.events`: no pickle, no sklearn, no I/O, so
they run in the parent process safely (ADR-015, Rule 1).

The one technique worth knowing is **lineage by fingerprint**. The hooks record
a content fingerprint of each fit's input (`x`) and output (`x_out`). Starting
from the data a split consumed, walking `x_out -> x` edges backwards finds every
step that produced it. A scaler fitted on all rows only matters if its output
actually fed the split; unrelated preprocessing in the same notebook does not
raise a hypothesis. Object identity would not do: `.values`, `.copy()` and
`pd.concat` all change `id()` without changing the story (ADR-014).

Every hypothesis here is a *claim to test*. "Fitted before the split" is a fact
about call order; whether it moved the score is what the intervention measures.
"""

from __future__ import annotations

from typing import Any

from app.audit.inspect.hypothesis import Hypothesis
from app.audit.trace.model import PipelineTrace

_SPLIT_CALLS = ("train_test_split", "cross_val_score", "cross_validate", "cross_val_predict")
_FIT_CALLS = ("fit", "fit_transform")
#: Searches expose `best_score_`; the hook records it on the fit event.
_SEARCH_MARKERS = ("best_score_",)
#: A reported score within this of `best_score_` is the search's own number.
_BEST_SCORE_TOLERANCE = 1e-6


def structural_hypotheses(trace: PipelineTrace) -> list[Hypothesis]:
    top = [e for e in trace.events if e.get("depth") == 0]
    # A hand-written fold loop's `.split()` is the split, but only when nothing else is: a
    # notebook with a train/test split or a cross_val_score call is inspected exactly as before.
    split = first_split(top) or next((e for e in top if e.get("call") == "split"), None)
    found: list[Hypothesis] = []
    if split is not None:
        found.extend(_fits_before_split(top, split))
        found.extend(_resampling_before_split(top, split))
    found.extend(_search_scored_on_test(top, trace))
    return found


# --- locating the split ---------------------------------------------------------


def first_split(top: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((e for e in top if e.get("call") in _SPLIT_CALLS), None)


def split_input(split: dict[str, Any]) -> dict[str, Any] | None:
    if split["call"] == "train_test_split":
        inputs = split.get("inputs") or []
        return inputs[0] if inputs else None
    return split.get("x")


def ancestors(top: list[dict[str, Any]], target_fp: str | None) -> set[str]:
    """Every fingerprint the split's input was derived from, itself included."""
    if not target_fp:
        return set()
    produced_by: dict[str, list[dict[str, Any]]] = {}
    for event in top:
        out = event.get("x_out")
        if out and out.get("fp"):
            produced_by.setdefault(out["fp"], []).append(event)
    seen = {target_fp}
    frontier = [target_fp]
    while frontier:
        for event in produced_by.get(frontier.pop(), []):
            parent = (event.get("x") or {}).get("fp")
            if parent and parent not in seen:
                seen.add(parent)
                frontier.append(parent)
    return seen


def full_data_rows(top: list[dict[str, Any]], split: dict[str, Any]) -> set[int]:
    """Row counts that mean "every row" for a step before this split.

    The split's own input, and the input of every resampler on its lineage: a resampler changes
    the row count by design, so a transformer fitted on every row *before* an oversampler sees
    fewer rows than the split does. Comparing only with the split's input once dropped such a
    transformer from the plan without a word (a real notebook, 2026-12-19: a ColumnTransformer
    on every row, then RandomOverSampler, then the split). A transformer fitted on some other
    row count, such as one partition of an earlier split, still matches neither.
    """
    data = split_input(split) or {}
    anc = ancestors(top, data.get("fp"))
    rows = {data.get("rows")} | {
        (e.get("x") or {}).get("rows")
        for e in top
        if e["seq"] < split["seq"]
        and e.get("call") == "fit_resample"
        and (e.get("x_out") or {}).get("fp") in anc
    }
    return {r for r in rows if isinstance(r, int)}


# --- the checks -----------------------------------------------------------------


def _fits_before_split(top: list[dict[str, Any]], split: dict[str, Any]) -> list[Hypothesis]:
    data = split_input(split)
    if data is None:
        return []
    total_rows = data.get("rows")
    full = full_data_rows(top, split)
    fed_split = ancestors(top, data.get("fp"))
    steps: list[dict[str, Any]] = []
    for event in top:
        if event["seq"] >= split["seq"]:
            break
        if event.get("call") not in _FIT_CALLS or "x_out" not in event:
            continue
        if event.get("module", "").startswith("imblearn"):
            continue  # resamplers have their own check
        if (event.get("x") or {}).get("rows") not in full:
            continue  # fitted on a subset: not "all rows"
        steps.append(event)
    if not steps:
        return []

    traced = [e for e in steps if (e["x_out"] or {}).get("fp") in fed_split]
    chosen, lineage = (traced, "fingerprint") if traced else (steps, "row-count")
    # The rows the steps saw, which before an oversampler are fewer than the split's.
    rows = max((e.get("x") or {}).get("rows") or 0 for e in chosen) or total_rows
    hypotheses = [_hypothesis("FIT_BEFORE_SPLIT", chosen, split, rows, lineage)]
    selectors = [e for e in chosen if e.get("module", "").startswith("sklearn.feature_selection")]
    if selectors:
        hypotheses.append(_hypothesis("SELECTION_BEFORE_SPLIT", selectors, split, rows, lineage))
    return hypotheses


def _hypothesis(
    kind: str, steps: list[dict[str, Any]], split: dict[str, Any], rows: Any, lineage: str
) -> Hypothesis:
    names = [s["cls"] for s in steps]
    supervised = any(s.get("y") is not None for s in steps)
    what = {
        "FIT_BEFORE_SPLIT": "fitted on all rows before the data was split",
        "SELECTION_BEFORE_SPLIT": (
            "chose features using all rows, test labels included, before the split"
        ),
    }[kind]
    return Hypothesis(
        kind=kind,  # type: ignore[arg-type]
        group="code",
        intervention="MOVE_TRANSFORMERS_INTO_FOLDS",
        summary=f"{', '.join(names)} {what} ({rows} rows).",
        evidence_seqs=(*(s["seq"] for s in steps), split["seq"]),
        lineage=lineage,  # type: ignore[arg-type]
        detail={
            "steps": names,
            "uses_target": supervised,
            "rows": rows,
            "split_call": split["call"],
        },
    )


def _resampling_before_split(top: list[dict[str, Any]], split: dict[str, Any]) -> list[Hypothesis]:
    data = split_input(split)
    if data is None:
        return []
    fed_split = ancestors(top, data.get("fp"))
    resamplers = [
        e
        for e in top
        if e["seq"] < split["seq"]
        and e.get("call") == "fit_resample"
        and e.get("module", "").startswith("imblearn")
    ]
    if not resamplers:
        return []
    traced = [e for e in resamplers if (e.get("x_out") or {}).get("fp") in fed_split]
    chosen, lineage = (traced, "fingerprint") if traced else (resamplers, "row-count")
    names = [e["cls"] for e in chosen]
    before = chosen[0].get("x", {}).get("rows")
    after = chosen[-1].get("x_out", {}).get("rows")
    return [
        Hypothesis(
            kind="RESAMPLE_BEFORE_SPLIT",
            group="code",
            intervention="MOVE_RESAMPLING_INTO_FOLDS",
            summary=(
                f"{', '.join(names)} resampled the whole dataset ({before} -> {after} rows) "
                "before the split, so synthetic or duplicated rows can land in the test set."
            ),
            evidence_seqs=(*(e["seq"] for e in chosen), split["seq"]),
            lineage=lineage,  # type: ignore[arg-type]
            detail={"samplers": names, "rows_before": before, "rows_after": after},
        )
    ]


def _search_scored_on_test(top: list[dict[str, Any]], trace: PipelineTrace) -> list[Hypothesis]:
    searches = [e for e in top if e.get("call") == "fit" and any(m in e for m in _SEARCH_MARKERS)]
    if not searches:
        return []
    test_fps = _test_partition_fps(top)
    claimed = trace.claimed_score.value if trace.claimed_score else None
    found: list[Hypothesis] = []
    for search in searches:
        fp = (search.get("x") or {}).get("fp")
        best = search.get("best_score_")
        on_test = fp in test_fps
        reported_best = (
            claimed is not None
            and isinstance(best, int | float)
            and abs(claimed - best) <= _BEST_SCORE_TOLERANCE
        )
        if not (on_test or reported_best):
            continue
        reason = (
            "was fitted on the held-out test partition"
            if on_test
            else "reports the search's own best_score_ as the final score"
        )
        found.append(
            Hypothesis(
                kind="SEARCH_SCORED_ON_TEST",
                group="code",
                intervention="NESTED_CV",
                summary=(
                    f"{search['cls']} {reason}: the hyperparameters were chosen on the same "
                    "data the score is measured on."
                ),
                evidence_seqs=(search["seq"],),
                detail={
                    "search": search["cls"],
                    "on_test_partition": on_test,
                    "reported_best": reported_best,
                },
            )
        )
    return found


def _test_partition_fps(top: list[dict[str, Any]]) -> set[str]:
    """For `train_test_split(a, b, ...)` the outputs interleave train, test:
    `[a_train, a_test, b_train, b_test]`, so test partitions are odd positions."""
    fps: set[str] = set()
    for event in top:
        if event.get("call") == "train_test_split":
            outputs = event.get("outputs") or []
            fps.update(o["fp"] for o in outputs[1::2] if o and o.get("fp"))
    return fps
