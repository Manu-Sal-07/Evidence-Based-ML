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

from app.audit.inspect.structural import ancestors, first_split, split_input
from app.audit.trace.model import METRIC_KWARGS, ClaimedScore

_CV_CALLS = ("cross_val_score", "cross_validate", "cross_val_predict")

PlanKind = Literal["holdout", "cv", "unverifiable"]
_TRANSFORM_CALLS = ("fit_transform", "transform")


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
    reasons: tuple[str, ...] = ()


def build_plan(events: list[dict[str, Any]], claimed: ClaimedScore | None) -> ReconstructionPlan:
    top = [e for e in events if e.get("depth") == 0]
    if claimed is None:
        return _no("no claimed score was identified, so there is nothing to reproduce")
    if claimed.metric.startswith("search:"):
        return _no(
            "the claimed score is a search's own best_score_; replaying searches is not supported"
        )
    split = _claimed_cv_call(top, claimed) or first_split(top)
    if split is None:
        return _no("no train/test split or cross-validation call was traced")
    pre = _pre_split_seqs(top, split)
    if split["call"] == "train_test_split":
        return _holdout(top, split, pre, claimed)
    return _cv(split, pre, claimed)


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


def _no(reason: str) -> ReconstructionPlan:
    return ReconstructionPlan(kind="unverifiable", reasons=(reason,))


def _pre_split_seqs(top: list[dict[str, Any]], split: dict[str, Any]) -> tuple[int, ...]:
    data = split_input(split) or {}
    anc = ancestors(top, data.get("fp"))
    return tuple(
        e["seq"]
        for e in top
        if e["seq"] < split["seq"]
        and e.get("call") in ("fit_transform", "fit_resample")
        and (e.get("x_out") or {}).get("fp") in anc
        # A sampler changes the row count by design; a transformer must not.
        and (e.get("call") == "fit_resample" or (e.get("x") or {}).get("rows") == data.get("rows"))
    )


def _cv(split: dict[str, Any], pre: tuple[int, ...], claimed: ClaimedScore) -> ReconstructionPlan:
    if not claimed.metric.startswith("cv:"):
        return _no(
            f"a cross-validation call ran, but the claimed score ({claimed.metric}) is not its mean"
        )
    return ReconstructionPlan(
        kind="cv",
        split_seq=split["seq"],
        pre_split_seqs=pre,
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
    if first_x_fp not in train or y_fp not in train:
        return _no("the final fit's data is not the training partition of the split")
    return ReconstructionPlan(
        kind="holdout",
        split_seq=split["seq"],
        pre_split_seqs=pre,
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
        if producer["call"] == "fit_transform":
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
