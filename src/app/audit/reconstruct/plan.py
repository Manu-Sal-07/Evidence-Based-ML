"""What to replay, decided from trace events alone.

Pure: no pickle, no sklearn, no I/O. The plan names events by `seq`; the worker
(which may open the capture) turns those into objects. Keeping the *decision*
here and the *execution* there means everything that can be wrong about how a
pipeline was reconstructed is testable without loading a single pickle.

Two shapes are reconstructed:

- **holdout**: `train_test_split`, an optional chain of transformers fitted on
  the training partition, a final estimator fitted on it, a metric on the test
  partition.
- **cv**: a `cross_val_score`-style helper called with an estimator (usually a
  `Pipeline`) and a splitter.

Anything else is `unverifiable`, with the reason, rather than guessed at. The
fidelity check exists so that "we could not rebuild this" is a stated outcome.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.audit.inspect.structural import ancestors, first_split, full_data_rows, split_input
from app.audit.trace.model import (
    METRIC_KWARGS,
    ClaimedScore,
    FoldLoop,
    fold_loops,
    target_means,
)

_CV_CALLS = ("cross_val_score", "cross_validate", "cross_val_predict")

PlanKind = Literal["holdout", "cv", "unverifiable"]
_TRANSFORM_CALLS = ("fit_transform", "transform", "fit_resample")


class ReconstructionPlan(BaseModel):
    """Plain data, so it can cross into the worker as JSON."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: PlanKind
    split_seq: int | None = None
    #: Transformers fitted on all rows before the split, in order. Not needed
    #: for the replay itself (the split's input already includes them) but they
    #: are what week 3's interventions move into the folds.
    pre_split_seqs: tuple[int, ...] = ()
    #: Holdout only: fits applied to the training partition before the final
    #: estimator, in order (`fit_transform` events, or the `fit` of a
    #: fit-then-`transform` pair).
    post_split_seqs: tuple[int, ...] = ()
    final_seq: int | None = None
    #: Holdout only: which input array of `train_test_split` is X and which is y.
    x_index: int | None = None
    y_index: int | None = None
    metric: str | None = None
    #: Holdout only: the allow-listed arguments the user's metric call was made with
    #: (`hooks.METRIC_KWARGS`), e.g. `{"multi_class": "ovr"}`.
    metric_kwargs: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
    claimed_value: float | None = None
    #: CV only: the folds come from a hand-written `for tr, va in splitter.split(X, y)` loop,
    #: not from `cross_val_score`. `split_seq` is then the `.split()` call and `final_seq` the
    #: model the loop fits; the metric, with `metric_kwargs`, is the loop's own.
    fold_loop: bool = False
    #: One model per target, then the mean: the claim is the average of these plans' scores.
    #: The other fields mirror `targets[0]`, so code that reads one target (data checks, the
    #: reference pipeline) works on the first one unchanged.
    targets: tuple[ReconstructionPlan, ...] = ()
    #: Steps fitted on all rows before the split whose output was written into the frame
    #: (`df["c"] = enc.fit_transform(df["c"])`), so fingerprints cannot follow it. Each chain
    #: is the seqs of the steps' fits, in order (TF-IDF then PCA is one chain). Candidates only:
    #: the analysis worker uses a chain only if its recomputed output *is* some of the model's
    #: input columns (ADR-025).
    column_chains: tuple[tuple[int, ...], ...] = ()
    reasons: tuple[str, ...] = ()


def build_plan(events: list[dict[str, Any]], claimed: ClaimedScore | None) -> ReconstructionPlan:
    top = [e for e in events if e.get("depth") == 0]
    if claimed is None:
        return _no("no claimed score was identified, so there is nothing to reproduce")
    if claimed.metric.startswith("search:"):
        return _no(
            "the claimed score is a search's own best_score_; replaying searches is not supported"
        )
    if claimed.metric.startswith("mean:"):
        return _mean_over_targets(events, claimed)
    if claimed.metric.startswith("fold:"):
        return _fold_loop(top, claimed)
    split = _claimed_cv_call(top, claimed) or first_split(top)
    if split is None:
        return _no("no train/test split or cross-validation call was traced")
    if split["call"] == "train_test_split":
        return _holdout_any_split(top, claimed)
    return _cv(top, split, _pre_split_seqs(top, split), claimed)


def _holdout_any_split(top: list[dict[str, Any]], claimed: ClaimedScore) -> ReconstructionPlan:
    """The split the claimed score's model was trained on: the latest `train_test_split` before
    the claimed metric that the final fit's data traces back to. Only the first split used to
    be tried, so a notebook that splits once per target could only ever replay the first."""
    scored = [
        e
        for e in top
        if e.get("metric") == claimed.metric
        and e.get("value") is not None
        and abs(e["value"] - claimed.value) < 1e-9
    ]
    before = scored[-1]["seq"] if scored else float("inf")
    splits = [e for e in top if e.get("call") == "train_test_split" and e["seq"] < before]
    first: ReconstructionPlan | None = None
    for split in reversed(splits):
        plan = _holdout(top, split, _pre_split_seqs(top, split), claimed)
        if plan.kind != "unverifiable":
            return plan
        first = first or plan
    return first or _no("no train/test split was traced before the claimed score")


def _mean_over_targets(events: list[dict[str, Any]], claimed: ClaimedScore) -> ReconstructionPlan:
    """One plan per target, each found exactly as a single claim would be; all must hold."""
    inner = claimed.metric.removeprefix("mean:")
    windows = [
        values
        for _, mean, metric, values in target_means(events)
        if metric == claimed.metric and abs(mean - claimed.value) < 1e-9
    ]
    if not windows:
        return _no("the claimed mean over targets could not be matched to its scores")
    values = max(windows, key=len)
    parts: list[ReconstructionPlan] = []
    for i, value in enumerate(values, start=1):
        part = build_plan(events, ClaimedScore(value=value, metric=inner, source="printed"))
        if part.kind == "unverifiable":
            return _no(f"target {i} of {len(values)}: " + "; ".join(part.reasons))
        parts.append(part)
    return parts[0].model_copy(update={"targets": tuple(parts), "claimed_value": claimed.value})


def _claimed_cv_call(top: list[dict[str, Any]], claimed: ClaimedScore) -> dict[str, Any] | None:
    """The cross-validation call whose mean *is* the claimed score, when several ran.

    A notebook that scores one model per target (seven `cross_val_score` calls) claims one of
    them; replaying the first instead compares two different numbers and reports a divergence
    that is the audit's own mistake.
    """
    if not claimed.metric.startswith("cv:"):
        return None
    for event in top:
        scores = event.get("scores")
        if (
            event.get("call") in _CV_CALLS
            and isinstance(scores, list)
            and scores
            and abs(sum(scores) / len(scores) - claimed.value) < 1e-9
        ):
            return event
    return None


def _safe_metric_kwargs(raw: Any) -> dict[str, str | int | float | bool | None]:
    if not isinstance(raw, dict):
        return {}
    return {
        k: v
        for k, v in raw.items()
        if k in METRIC_KWARGS and (v is None or isinstance(v, str | int | float | bool))
    }


def _fold_loop(top: list[dict[str, Any]], claimed: ClaimedScore) -> ReconstructionPlan:
    """A hand-written CV loop, reconstructed as the `cross_val_score` call it is equivalent to:
    the splitter as captured at `.split()`, the model the loop fits, the loop's metric.

    Supported: preprocessing before the loop (it becomes `pre_split_seqs`, which is what
    MOVE_TRANSFORMERS_INTO_FOLDS needs) and one model fitted per fold. Not yet: steps fitted
    *inside* the loop, which the replay would skip; such a loop is refused here rather than
    replayed wrongly and left to the fidelity check.
    """
    metric = claimed.metric.removeprefix("fold:")
    loop: FoldLoop | None = next(
        (
            lp
            for lp in fold_loops(top)
            if lp.metric == metric and abs(lp.mean - claimed.value) < 1e-9
        ),
        None,
    )
    if loop is None:
        return _no("the claimed fold-loop mean could not be matched to its folds")
    split, first_score = loop.split, loop.scored[0]
    inside = [e for e in top if split["seq"] < e["seq"] < first_score["seq"]]
    if any(e.get("call") in ("fit_transform", "fit_resample") for e in inside):
        return _no(
            "the loop fits a preprocessing step inside each fold; "
            "replaying in-loop steps is not supported yet"
        )
    finals = [
        e for e in inside if e.get("call") == "fit" and "x_out" not in e and e.get("y") is not None
    ]
    if not finals:
        return _no("no model was fitted inside the fold loop before its first score")
    return ReconstructionPlan(
        kind="cv",
        split_seq=split["seq"],
        pre_split_seqs=_pre_split_seqs(top, split),
        column_chains=_column_chains(top, split, _pre_split_seqs(top, split)),
        final_seq=finals[-1]["seq"],
        metric=metric,
        metric_kwargs=_safe_metric_kwargs(first_score.get("kwargs")),
        claimed_value=claimed.value,
        fold_loop=True,
    )


def _no(reason: str) -> ReconstructionPlan:
    return ReconstructionPlan(kind="unverifiable", reasons=(reason,))


def _input_fps(event: dict[str, Any]) -> set[str]:
    described = [event.get(k) for k in ("x", "y", "groups")] + list(event.get("inputs") or [])
    return {d["fp"] for d in described if isinstance(d, dict) and d.get("fp")}


def _column_chains(
    top: list[dict[str, Any]], split: dict[str, Any], pre: tuple[int, ...]
) -> tuple[tuple[int, ...], ...]:
    """Candidate chains of steps whose output was assigned into the frame before the split.

    A candidate is fitted on all rows (the split input's row count) before the split, and is not
    already traced by fingerprint (`pre`). It is a `fit_transform`, or a `fit` followed by a
    `transform` of the same object. Candidates are linked into chains where one's output is
    the next one's input; each chain runs from a step whose input no candidate produced.

    A step whose output some other traced call consumed (another target's split, another
    model's fit) is not a candidate: its lineage is not lost, it just went elsewhere. Had it
    fed this model, it would already be in `pre`.
    """
    full = full_data_rows(top, split)
    if not full:
        return ()
    nodes: list[tuple[int, str | None, str | None]] = []  # (fit seq, input fp, output fp)
    node_events: set[int] = set()
    for e in top:
        if e["seq"] >= split["seq"] or (e.get("x") or {}).get("rows") not in full:
            continue
        if e.get("module", "").startswith("imblearn") or "x_out" not in e:
            continue
        fit_seq: int | None = None
        if e.get("call") == "fit_transform" and e["seq"] not in pre:
            fit_seq = e["seq"]
        elif e.get("call") == "transform":
            fit = next(
                (
                    f
                    for f in reversed(top)
                    if f["seq"] < e["seq"]
                    and f.get("call") == "fit"
                    and f.get("obj") == e.get("obj")
                ),
                None,
            )
            if (
                fit is not None
                and (fit.get("x") or {}).get("rows") in full
                and fit["seq"] not in pre
            ):
                fit_seq = fit["seq"]
        if fit_seq is not None:
            nodes.append((fit_seq, (e.get("x") or {}).get("fp"), (e["x_out"] or {}).get("fp")))
            node_events.add(e["seq"])
    consumed = {fp for e in top if e["seq"] not in node_events for fp in _input_fps(e)}
    nodes = [n for n in nodes if not (n[2] and n[2] in consumed)]
    produced = {out for _, _, out in nodes if out}
    chains: list[tuple[int, ...]] = []

    def extend(chain: tuple[int, ...], out: str | None) -> None:
        children = [n for n in nodes if out and n[1] == out and n[0] not in chain]
        if not children:
            chains.append(chain)
        for child in children:
            extend((*chain, child[0]), child[2])

    for seq, inp, out in nodes:
        if inp not in produced:
            extend((seq,), out)
    return tuple(dict.fromkeys(chains))


def _pre_split_seqs(top: list[dict[str, Any]], split: dict[str, Any]) -> tuple[int, ...]:
    data = split_input(split) or {}
    anc = ancestors(top, data.get("fp"))
    full = full_data_rows(top, split)
    return tuple(
        e["seq"]
        for e in top
        if e["seq"] < split["seq"]
        and e.get("call") in ("fit_transform", "fit_resample")
        and (e.get("x_out") or {}).get("fp") in anc
        # A sampler changes the row count by design; a transformer must see every row.
        and (e.get("call") == "fit_resample" or (e.get("x") or {}).get("rows") in full)
    )


def _cv(
    top: list[dict[str, Any]], split: dict[str, Any], pre: tuple[int, ...], claimed: ClaimedScore
) -> ReconstructionPlan:
    if not claimed.metric.startswith("cv:"):
        return _no(
            f"a cross-validation call ran, but the claimed score ({claimed.metric}) is not its mean"
        )
    return ReconstructionPlan(
        kind="cv",
        split_seq=split["seq"],
        pre_split_seqs=pre,
        column_chains=_column_chains(top, split, pre),
        metric=claimed.metric.removeprefix("cv:"),
        claimed_value=claimed.value,
    )


def _holdout(
    top: list[dict[str, Any]], split: dict[str, Any], pre: tuple[int, ...], claimed: ClaimedScore
) -> ReconstructionPlan:
    outputs = [(o or {}).get("fp") for o in split.get("outputs") or []]
    train = {fp: i for i, fp in enumerate(outputs) if i % 2 == 0 and fp}
    if not train:
        return _no("the train/test split's outputs could not be fingerprinted")
    metric_events = [
        e
        for e in top
        if e.get("metric") == claimed.metric
        and e.get("value") is not None
        and abs(e["value"] - claimed.value) < 1e-9
    ]
    if not metric_events:
        return _no(f"the claimed {claimed.metric} call was not found at the top level")
    metric = metric_events[-1]
    finals = [
        e
        for e in top
        if split["seq"] < e["seq"] < metric["seq"]
        and e.get("call") == "fit"
        and "x_out" not in e
        and e.get("y") is not None
    ]
    if not finals:
        return _no("no estimator was fitted between the split and the claimed metric")
    final = finals[-1]

    chain = _post_split_chain(top, final, train)
    if chain is None:
        return _no("the final estimator's input could not be traced back to the training partition")
    steps, first_x_fp = chain
    y_fp = (final.get("y") or {}).get("fp")
    # A resampler changes y too: follow the final fit's y back through it.
    for e in reversed([e for e in top if e["seq"] in steps and e.get("call") == "fit_resample"]):
        if (e.get("y_out") or {}).get("fp") == y_fp:
            y_fp = (e.get("y") or {}).get("fp")
    if first_x_fp not in train or y_fp not in train:
        return _no("the final fit's data is not the training partition of the split")
    return ReconstructionPlan(
        kind="holdout",
        split_seq=split["seq"],
        pre_split_seqs=pre,
        column_chains=_column_chains(top, split, pre),
        post_split_seqs=tuple(steps),
        final_seq=final["seq"],
        x_index=train[first_x_fp] // 2,
        y_index=train[y_fp] // 2,
        metric=claimed.metric,
        metric_kwargs=_safe_metric_kwargs(metric.get("kwargs")),
        claimed_value=claimed.value,
    )


def _post_split_chain(
    top: list[dict[str, Any]], final: dict[str, Any], train: dict[str, int]
) -> tuple[list[int], str] | None:
    """Walk back from the final fit's input to the training partition,
    collecting the transformers fitted on the way. Returns them oldest first,
    plus the fingerprint of the training array the chain started from."""
    fp = (final.get("x") or {}).get("fp")
    steps: list[int] = []
    for _ in range(len(top) + 1):  # a chain cannot be longer than the trace
        if fp in train:
            return list(reversed(steps)), fp
        producer = next(
            (
                e
                for e in top
                if e["seq"] < final["seq"]
                and e.get("call") in _TRANSFORM_CALLS
                and (e.get("x_out") or {}).get("fp") == fp
            ),
            None,
        )
        if producer is None:
            return None
        if producer["call"] in ("fit_transform", "fit_resample"):
            # A resampler after the split (SMOTE on the training part only) is a legitimate
            # step of the pipeline: it is replayed on the training part, never the test part.
            steps.append(producer["seq"])
        else:  # `transform`: its `fit` is the earlier call on the same object
            fitted = next(
                (
                    e
                    for e in reversed(top)
                    if e["seq"] < producer["seq"]
                    and e.get("call") == "fit"
                    and e.get("obj") == producer.get("obj")
                ),
                None,
            )
            if fitted is None:
                return None
            steps.append(fitted["seq"])
            producer = fitted
        fp = (producer.get("x") or {}).get("fp")
    return None
