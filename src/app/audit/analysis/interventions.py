"""The intervention engine: re-measure the user's score with one problem fixed.

Runs only in the analysis worker (it uses unpickled estimators and arrays). It reports
**numbers**, per-repeat scores for the user's protocol and for the fixed protocol, paired by
repeat index. It does not say CONFIRMED or INFLATED; the verdict policy in the parent does,
from these numbers alone.

How a repeat works. A repeat `r` shifts every integer `random_state` (the user's splitter,
their estimators, any sampler) by `r`; repeat 0 is the user's own seeds, byte for byte. The
user's protocol and the fixed protocol both run at repeat `r`, so the difference per repeat
isolates the fix from seed luck. The user's protocol is *re-run here*, not copied from the
claimed number, so both sides are measured the same way.

Interventions are an allow-list of fixed operations on that protocol. Nothing here executes
anything from a notebook that was not already captured as an estimator object.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.audit.analysis import column_steps
from app.audit.analysis.models import (
    InterveneRequest,
    InterveneResult,
    InterventionSpec,
    Measurement,
)
from app.audit.reconstruct.plan import ReconstructionPlan
from app.audit.reconstruct.replay import PROBA_METRICS, CaptureItems, MissingItem, cv_item

Scorer = Callable[[Any, Any, Any], float]


@dataclass(frozen=True)
class Variant:
    """A protocol. The default value is the user's own."""

    move_transformers: bool = False
    move_samplers: bool = False
    drop: tuple[str, ...] = ()
    dedupe: bool = False
    group: tuple[str, ...] = ()
    time: str | None = None

    def moves(self, step: Any) -> bool:
        return self.move_samplers if _is_sampler(step) else self.move_transformers


@dataclass
class Setup:
    kind: str
    raw_x: pd.DataFrame
    y: np.ndarray
    pre_steps: list[Any]
    post_steps: list[Any]
    final: Any
    scorer: Scorer
    split: dict[str, Any] = field(default_factory=dict)
    cv: Any = None
    cv_groups: np.ndarray | None = None
    stratified: bool = False
    #: Steps assigned into the frame before the split, verified by value (column_steps).
    column_chains: list[column_steps.ColumnChain] = field(default_factory=list)
    #: Why candidate chains were not used, for an honest Unsupported reason.
    column_notes: list[str] = field(default_factory=list)


class Unsupported(Exception):  # noqa: N818 - a domain word, not an error suffix
    """This combination cannot be measured faithfully; the reason goes in the report."""


def _is_sampler(step: Any) -> bool:
    return hasattr(step, "fit_resample")


def _frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.reset_index(drop=True)
    array = np.asarray(value)
    return pd.DataFrame(array, columns=[f"c{i}" for i in range(array.shape[1])])


def _array(value: Any) -> np.ndarray:
    return np.asarray(value).ravel()


# --- loading -----------------------------------------------------------------------------


def _raw_y(pre: list[dict[str, Any]]) -> str | None:
    """The target before any step touched it: the earliest recorded `y`. A transformer
    called without `y` (a scaler) has none, and a sampler's output `y` is a later step's input,
    never the first one's, so the first non-empty `y` is the raw one."""
    return next((p["y"] for p in pre if p.get("y")), None)


def load_setup(items: CaptureItems, plan: ReconstructionPlan) -> Setup:
    from sklearn import metrics
    from sklearn.base import is_classifier
    from sklearn.model_selection import check_cv

    pre = [items.get(f"est:{seq}") for seq in plan.pre_split_seqs]
    pre_steps = [p["estimator"] for p in pre]
    if plan.kind == "cv":
        item = cv_item(items, plan)
        final = item["estimator"]
        x_fp = pre[0]["x"] if pre else item["x"]
        y_fp = _raw_y(pre) or item["y"]
        raw_x, y = _frame(items.data(x_fp)), _array(items.data(y_fp))
        scoring = item.get("scoring") or None
        scorer: Scorer = (
            (lambda m, x, t: float(m.score(x, t)))
            if scoring is None
            else (lambda m, x, t: float(metrics.get_scorer(scoring)(m, x, t)))
        )
        cv = check_cv(item["cv"], y, classifier=is_classifier(final))
        groups = items.data(item["groups"]) if item.get("groups") else None
        return _with_columns(items, plan, Setup(
            "cv", raw_x, y, pre_steps, [], final, scorer, cv=cv,
            cv_groups=None if groups is None else _array(groups),
        ))  # fmt: skip

    split = items.get(f"split:{plan.split_seq}")
    arrays = [items.data(fp) for fp in split["arrays"]]
    raw_x = _frame(items.data(pre[0]["x"]) if pre else arrays[int(plan.x_index)])  # type: ignore[arg-type]
    y_fp = _raw_y(pre)
    y = _array(items.data(y_fp) if y_fp else arrays[int(plan.y_index)])  # type: ignore[arg-type]
    post = [items.get(f"est:{seq}")["estimator"] for seq in plan.post_split_seqs]
    final = items.get(f"est:{plan.final_seq}")["estimator"]
    metric = getattr(metrics, str(plan.metric))

    def holdout_scorer(model: Any, x: Any, t: Any) -> float:
        if plan.metric in PROBA_METRICS:
            proba = model.predict_proba(x)
            scored = proba[:, 1] if proba.shape[1] == 2 else proba
            return float(metric(t, scored, **plan.metric_kwargs))
        return float(metric(t, model.predict(x), **plan.metric_kwargs))

    return _with_columns(items, plan, Setup(
        "holdout", raw_x, y, pre_steps, post, final, holdout_scorer,
        split=split, stratified=bool(split.get("stratify")),
    ))  # fmt: skip


def _with_columns(items: CaptureItems, plan: ReconstructionPlan, setup: Setup) -> Setup:
    if plan.column_chains:
        setup.column_chains, setup.column_notes = column_steps.resolve(
            plan.column_chains, items, setup.raw_x, _fresh
        )
    return setup


# --- one repeat --------------------------------------------------------------------------


def _shift(value: Any, repeat: int) -> Any:
    return value + repeat if isinstance(value, int) and not isinstance(value, bool) else value


def _fresh(step: Any, repeat: int) -> Any:
    from sklearn.base import clone

    new = clone(step)
    shifted = {
        key: _shift(value, repeat)
        for key, value in new.get_params(deep=True).items()
        if key.endswith("random_state") and isinstance(value, int)
    }
    if shifted:
        new.set_params(**shifted)
    return new


def _take(x: Any, index: np.ndarray) -> Any:
    return x.iloc[index] if isinstance(x, pd.DataFrame) else x[index]


def _labels(x: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    missing = [c for c in columns if c not in x.columns]
    if missing:
        raise Unsupported(f"column(s) {missing} are not among the captured features")
    return (
        x[list(columns)].astype(str).agg("|".join, axis=1).astype("category").cat.codes.to_numpy()
    )


def _holdout_fraction(split: dict[str, Any], n: int) -> float:
    size, train = split.get("test_size"), split.get("train_size")
    if size is None:
        return 0.25 if train is None else (1 - train if isinstance(train, float) else 1 - train / n)
    return float(size) if isinstance(size, float) else size / n


def _folds(
    setup: Setup, variant: Variant, x: pd.DataFrame, y: np.ndarray, repeat: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import (
        GroupKFold,
        GroupShuffleSplit,
        TimeSeriesSplit,
        train_test_split,
    )

    n = len(y)
    holdout = setup.kind == "holdout"
    k = 5 if holdout else int(setup.cv.get_n_splits())
    if variant.time is not None:
        if variant.time not in x.columns:
            raise Unsupported(f"time column {variant.time!r} is not among the captured features")
        order = np.argsort(x[variant.time].to_numpy(), kind="stable")
        if holdout:
            cut = int(n * (1 - _holdout_fraction(setup.split, n)))
            return [(order[:cut], order[cut:])]
        return [(order[t], order[v]) for t, v in TimeSeriesSplit(n_splits=k).split(order)]
    if variant.group:
        groups = _labels(x, variant.group)
        if holdout:
            size = _holdout_fraction(setup.split, n)
            splitter: Any = GroupShuffleSplit(n_splits=1, test_size=size, random_state=repeat)
        else:
            splitter = GroupKFold(n_splits=k, shuffle=True, random_state=repeat)
        return [(np.asarray(t), np.asarray(v)) for t, v in splitter.split(x, y, groups)]
    if holdout:
        split = setup.split
        train, test = train_test_split(
            np.arange(n),
            test_size=split["test_size"],
            train_size=split["train_size"],
            shuffle=split["shuffle"],
            random_state=_shift(split["random_state"], repeat)
            if split["random_state"] is not None
            else repeat,
            stratify=y if setup.stratified else None,
        )
        return [(train, test)]
    cv = copy.deepcopy(setup.cv)
    if isinstance(getattr(cv, "random_state", None), int) and getattr(cv, "shuffle", True):
        cv.random_state = cv.random_state + repeat
    return [(np.asarray(t), np.asarray(v)) for t, v in cv.split(x, y, setup.cv_groups)]


def _model(setup: Setup, moved: list[Any], repeat: int) -> Any:
    steps = [_fresh(s, repeat) for s in [*moved, *setup.post_steps]] + [_fresh(setup.final, repeat)]
    if len(steps) == 1:
        return steps[0]
    if any(_is_sampler(s) for s in steps):
        from imblearn.pipeline import make_pipeline as imb_pipeline  # type: ignore[import-untyped]

        return imb_pipeline(*steps)
    from sklearn.pipeline import make_pipeline

    return make_pipeline(*steps)


def run_repeat(setup: Setup, variant: Variant, repeat: int) -> float:
    x, y = setup.raw_x, setup.y
    if variant.dedupe:
        keys = pd.util.hash_pandas_object(x.assign(__y__=y), index=False).to_numpy()
        keep = np.sort(np.unique(keys, return_index=True)[1])
        x, y = x.iloc[keep].reset_index(drop=True), y[keep]
    if variant.drop:
        absent = [c for c in variant.drop if c not in x.columns]
        if absent:
            raise Unsupported(f"column(s) {absent} are not among the captured features")
        x = x.drop(columns=list(variant.drop))

    moved = [s for s in setup.pre_steps if variant.moves(s)]
    outside = [s for s in setup.pre_steps if not variant.moves(s)]
    resampled_outside = any(_is_sampler(s) for s in outside)
    if resampled_outside and (variant.group or variant.time or variant.dedupe):
        raise Unsupported(
            "row-changing resampling before the split cannot be combined with this fix"
        )
    for step in outside:
        step = _fresh(step, repeat)  # noqa: PLW2901
        if _is_sampler(step):
            x, y = step.fit_resample(x, y)
            x, y = (x if isinstance(x, pd.DataFrame) else _frame(x)), _array(y)
        else:
            x = step.fit_transform(x, y)

    in_folds = setup.column_chains if variant.move_transformers else []
    if variant.move_transformers and setup.column_notes:
        # A partial move can only under-correct, so it must never clear the whole hypothesis.
        raise Unsupported(
            "not every step fitted before the split could be traced into the model's input "
            "columns, so moving only some of them would not test the hypothesis ("
            + "; ".join(setup.column_notes)
            + ")"
        )
    if in_folds and (variant.dedupe or resampled_outside):
        raise Unsupported(
            "a step assigned into the frame cannot be moved into the folds when rows are "
            "removed or resampled before the split"
        )
    frame = x if isinstance(x, pd.DataFrame) else _frame(x)
    scores = []
    for train, test in _folds(setup, variant, frame, y, repeat):
        xf = column_steps.apply_in_fold(in_folds, frame, train, _fresh, repeat) if in_folds else x
        model = _model(setup, moved, repeat)
        model.fit(_take(xf, train), y[train])
        scores.append(setup.scorer(model, _take(xf, test), y[test]))
    return float(np.mean(scores))


# --- specs -> a variant ------------------------------------------------------------------


def variant_for(specs: list[InterventionSpec], setup: Setup) -> Variant:
    kinds = {s.kind for s in specs}
    if "GROUP_SPLIT" in kinds and "TIME_SPLIT" in kinds:
        raise Unsupported("a split cannot be both grouped and time-ordered")
    if (
        "MOVE_TRANSFORMERS_INTO_FOLDS" in kinds
        and not any(not _is_sampler(s) for s in setup.pre_steps)
        and not setup.column_chains
    ):
        raise Unsupported(
            "no transformer fitted before the split could be traced into the data the model "
            "was trained on, by fingerprint or by value"
            + (f" ({'; '.join(setup.column_notes)})" if setup.column_notes else "")
        )
    if "MOVE_RESAMPLING_INTO_FOLDS" in kinds and not any(_is_sampler(s) for s in setup.pre_steps):
        raise Unsupported(
            "no resampler before the split could be traced into the data the model was "
            "trained on, so none can be moved"
        )
    columns = {k: [c for s in specs if s.kind == k for c in s.columns] for k in kinds}
    time_columns = columns.get("TIME_SPLIT", [])
    return Variant(
        move_transformers="MOVE_TRANSFORMERS_INTO_FOLDS" in kinds,
        move_samplers="MOVE_RESAMPLING_INTO_FOLDS" in kinds,
        drop=tuple(columns.get("DROP_COLUMN", [])),
        dedupe="DEDUPLICATE_THEN_SPLIT" in kinds,
        group=tuple(columns.get("GROUP_SPLIT", [])),
        time=time_columns[0] if time_columns else None,
    )


def _varies(setup: Setup, variant: Variant) -> str:
    """What differs between repeats, so the interval is described honestly."""
    if variant.time is not None:
        return "model_seed_only"
    if setup.kind == "cv" and not variant.group and not getattr(setup.cv, "shuffle", True):
        return "model_seed_only"
    return "split_and_model_seed"


def _mean_repeat(setups: list[Setup], variants: list[Variant], repeat: int) -> float:
    return float(np.mean([run_repeat(s, v, repeat) for s, v in zip(setups, variants, strict=True)]))


def intervene(directory: Any, request: InterveneRequest) -> InterveneResult:
    """Never raises for a single bad spec: that spec is `unverifiable` with its reason."""
    try:
        items = CaptureItems(directory)
        # One model per target: every target is re-run, and a repeat's score is their mean,
        # which is what the claim is. A single target is the one-element case.
        setups = [load_setup(items, t) for t in request.plan.targets or (request.plan,)]
        setup = setups[0]
    except (MissingItem, Exception) as exc:  # noqa: BLE001 - the capture is untrusted input
        reason = f"the pipeline could not be rebuilt: {type(exc).__name__}: {str(exc)[:160]}"
        return InterveneResult(
            measurements=[
                Measurement(specs=[s], status="unverifiable", reason=reason) for s in request.specs
            ]
        )
    groups = [request.specs] if request.mode == "combined" else [[s] for s in request.specs]
    repeats = range(request.repeats)
    user_scores: list[float] | None = None
    out: list[Measurement] = []
    for specs in groups:
        try:
            variants = [variant_for(specs, s) for s in setups]
            variant = variants[0]
            if user_scores is None:
                user_scores = [_mean_repeat(setups, [Variant()] * len(setups), r) for r in repeats]
            fixed = [_mean_repeat(setups, variants, r) for r in repeats]
        except Unsupported as exc:
            out.append(Measurement(specs=specs, status="unverifiable", reason=str(exc)))
        except Exception as exc:  # noqa: BLE001 - user estimators can raise anything
            out.append(
                Measurement(
                    specs=specs,
                    status="unverifiable",
                    reason=f"the re-run raised {type(exc).__name__}: {str(exc)[:160]}",
                )
            )
        else:
            out.append(
                Measurement(
                    specs=specs,
                    status="measured",
                    user_scores=user_scores,
                    fixed_scores=fixed,
                    varies=_varies(setup, variant),  # type: ignore[arg-type]
                )
            )
    return InterveneResult(measurements=out)
