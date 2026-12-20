"""Data checks on the captured frame: does the *data* make the claimed score untrustworthy?

Runs in the analysis worker (it opens the capture). It proposes candidates; it never
concludes. A candidate becomes a finding only if an intervention (Week 3) re-measures the
score with the problem fixed, so thresholds here are chosen to be selective enough that
the clean notebook produces nothing, not to be right on their own.

What the capture contains is what the estimator and the splitter saw: the feature frame
and the target. A column the user dropped before fitting (an ID, a date) is invisible.
So entity and time structure are inferred from the features themselves, and a user-confirmed
column can be supplied as a hint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.audit.analysis.models import DataChecksResult, DataFinding
from app.audit.reconstruct.plan import ReconstructionPlan
from app.ml.association import measure_association

# --- thresholds, named so a reviewer can argue with them -------------------------------
#: A feature must carry at least this much normalised mutual information about the target.
#: Not tuned on the audit fixtures alone: `ml/leakage.py` measured the strongest *legitimate*
#: feature across its 12-dataset suite at 0.50, and a noisy re-encoding of the target at 0.78.
#: At 0.10 (my first guess) the check flagged an ordinary strongest feature in three of our
#: six fixtures; the clean one's reaches 0.41, so even that module's 0.30 advisory floor would
#: still flag it. Hence 0.50. Precision here is still unmeasured on real notebooks; the
#: Week-5 benchmark is where it gets measured, and a wrong hypothesis only costs one
#: intervention run, not a wrong verdict.
PROXY_MIN_MI = 0.50
PROXY_MIN_OVER_NOISE = 4.0
#: ...and stand clear of the other features (a dataset where everything is predictive
#: has no outlier to blame).
PROXY_MIN_OVER_MEDIAN = 4.0
#: A float column whose values repeat this much is an entity-level attribute.
ENTITY_MAX_UNIQUE_RATIO = 0.5
ENTITY_MIN_GROUPS = 20
ENTITY_MIN_GROUPED_ROWS = 0.9
#: Report entity overlap when this share of validation rows has its group in train.
ENTITY_MIN_OVERLAP = 0.5
TIME_MIN_EARLIER = 0.3
DUPLICATE_MIN_SHARE = 0.01


def run_data_checks(
    x: pd.DataFrame,
    y: pd.Series[Any],
    folds: list[tuple[np.ndarray, np.ndarray]],
    *,
    entity_columns: list[str] | None = None,
) -> DataChecksResult:
    """`folds` are (train_idx, validation_idx) pairs, positional into `x`."""
    findings = [
        f
        for f in (
            _target_proxy(x, y),
            _entity_overlap(x, folds, entity_columns),
            _time_order(x, folds),
            _duplicates(x, folds),
        )
        if f is not None
    ]
    return DataChecksResult(findings=findings, rows=len(x), folds=len(folds))


def _target_proxy(x: pd.DataFrame, y: pd.Series[Any]) -> DataFinding | None:
    scores: dict[str, tuple[float, float]] = {}
    for column in x.columns:
        association = measure_association(
            x[column].reset_index(drop=True), y.reset_index(drop=True)
        )
        scores[str(column)] = (association.score, association.noise_floor)
    if len(scores) < 2:
        return None
    ranked = sorted(scores.items(), key=lambda item: -item[1][0])
    name, (score, floor) = ranked[0]
    others = [s for _, (s, _) in ranked[1:]]
    median_other = float(np.median(others))
    if (
        score >= PROXY_MIN_MI
        and score >= PROXY_MIN_OVER_NOISE * floor
        and score >= PROXY_MIN_OVER_MEDIAN * max(median_other, 1e-9)
    ):
        return DataFinding(
            kind="TARGET_PROXY_COLUMN",
            intervention="DROP_COLUMN",
            summary=(
                f"'{name}' says far more about the target (NMI {score:.3f}) than the other "
                f"features do (median {median_other:.3f}); it may be recorded after the outcome."
            ),
            columns=[name],
            measure=round(score, 4),
            detail={"noise_floor": round(floor, 4), "median_other": round(median_other, 4)},
        )
    return None


def _entity_groups(
    x: pd.DataFrame, columns: list[str] | None
) -> tuple[np.ndarray, list[str]] | None:
    """Group id per row, from user-confirmed columns or from float columns that repeat exactly."""
    if columns is None:
        columns = [
            str(c)
            for c in x.columns
            if pd.api.types.is_float_dtype(x[c])
            and not (x[c].dropna() % 1 == 0).all()
            and x[c].nunique() / len(x) <= ENTITY_MAX_UNIQUE_RATIO
        ]
        if not columns:
            return None
    elif not set(columns) <= set(map(str, x.columns)):
        return None
    codes = x[columns].astype(str).agg("|".join, axis=1).astype("category").cat.codes.to_numpy()
    sizes = np.bincount(codes)
    grouped_rows = float((sizes[codes] >= 2).mean())
    if columns is not None and len(sizes) < ENTITY_MIN_GROUPS:
        return None
    if grouped_rows < ENTITY_MIN_GROUPED_ROWS:
        return None
    return codes, columns


def _entity_overlap(
    x: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]], hint: list[str] | None
) -> DataFinding | None:
    found = _entity_groups(x, hint)
    if found is None or not folds:
        return None
    codes, columns = found
    overlaps = [float(np.isin(codes[val], codes[train]).mean()) for train, val in folds]
    overlap = float(np.mean(overlaps))
    if overlap < ENTITY_MIN_OVERLAP:
        return None
    return DataFinding(
        kind="ENTITY_OVERLAP",
        intervention="GROUP_SPLIT",
        summary=(
            f"Rows repeat in groups ({len(set(codes.tolist()))} groups over {len(x)} rows), and "
            f"{overlap:.0%} of validation rows share a group with training rows."
        ),
        columns=columns,
        measure=round(overlap, 4),
        detail={"groups": int(len(set(codes.tolist()))), "inferred": hint is None},
    )


def _time_proxy(x: pd.DataFrame) -> str | None:
    for column in x.columns:
        series = x[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            return str(column)
        if (
            pd.api.types.is_numeric_dtype(series)
            and series.nunique() == len(series)
            and series.is_monotonic_increasing
        ):
            return str(column)
    return None


def _time_order(x: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]) -> DataFinding | None:
    column = _time_proxy(x)
    if column is None or not folds:
        return None
    values = x[column].to_numpy()
    earlier = [float((values[val] < values[train].max()).mean()) for train, val in folds]
    share = float(np.mean(earlier))
    if share < TIME_MIN_EARLIER:
        return None
    return DataFinding(
        kind="TIME_ORDER_IGNORED",
        intervention="TIME_SPLIT",
        summary=(
            f"'{column}' orders the rows in time, but {share:.0%} of validation rows are earlier "
            "than the latest training row: the model is shown the future."
        ),
        columns=[column],
        measure=round(share, 4),
    )


def _can_tell_rows_apart(x: pd.DataFrame) -> bool:
    """Whether the columns have more possible value combinations than there are rows. If not,
    rows match by chance -- one 7-level feature over 26k customers "duplicated" every row
    (ADR-032) -- and a match is no evidence that a record was copied."""
    combinations = 1
    for column in x.columns:
        combinations *= max(int(x[column].nunique(dropna=False)), 1)
        if combinations >= len(x):
            return True
    return False


def _duplicates(x: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]) -> DataFinding | None:
    if not folds or not _can_tell_rows_apart(x):
        return None
    keys = pd.util.hash_pandas_object(x.reset_index(drop=True), index=False).to_numpy()
    shares = [float(np.isin(keys[val], keys[train]).mean()) for train, val in folds]
    share = float(np.mean(shares))
    if share < DUPLICATE_MIN_SHARE:
        return None
    return DataFinding(
        kind="CROSS_SPLIT_DUPLICATES",
        intervention="DEDUPLICATE_THEN_SPLIT",
        summary=f"{share:.1%} of validation rows are exact copies of training rows.",
        measure=round(share, 4),
    )


def plan_folds(
    plan: ReconstructionPlan,
    split: dict[str, Any],
    cv_item: dict[str, Any] | None,
    x: pd.DataFrame,
    y: Any,
    groups: Any,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Recompute the user's own folds (their splitter, their seed) as positional indices."""
    from sklearn.model_selection import check_cv, train_test_split

    n = len(x)
    if plan.kind == "holdout":
        idx = np.arange(n)
        train, val = train_test_split(
            idx,
            test_size=split["test_size"],
            train_size=split["train_size"],
            shuffle=split["shuffle"],
            random_state=split["random_state"],
            stratify=None if split.get("stratify") is None else y,
        )
        return [(train, val)]
    assert cv_item is not None
    splitter = check_cv(cv_item["cv"], y, classifier=True)
    return [(np.asarray(t), np.asarray(v)) for t, v in splitter.split(x, y, groups)]
