"""Replay the user's pipeline, unchanged, from the capture artifact.

**This module unpickles. It runs only inside the analysis worker, in a
sandbox** (ADR-015, Rule 1); the import-linter contract forbids every
parent-side module from importing it.

The replay does not rewrite or "improve" anything: it applies the user's own
cloned estimators to the user's own captured arrays with the user's own split
parameters. If that does not reproduce the claimed score, the reconstruction is
not faithful, and saying so is the point of the check.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from app.audit.analysis.models import Coverage, DataChecksResult, ReplayResult
from app.audit.reconstruct.plan import ReconstructionPlan

#: Metrics scored from a probability, not a hard label.
PROBA_METRICS = {"roc_auc_score", "average_precision_score", "log_loss"}


class MissingItem(Exception):  # noqa: N818 - reads better as a domain word than an error suffix
    def __init__(self, key: str, why: str) -> None:
        super().__init__(f"{key}: {why}")
        self.key = key


class CaptureItems:
    """Lazy access to `capture.pkl`. Items are unpickled one at a time, so a
    bad item fails the step that needs it, not the whole replay."""

    def __init__(self, directory: Path) -> None:
        self._blobs: dict[str, bytes] = pickle.loads((directory / "capture.pkl").read_bytes())  # noqa: S301
        self.missing: list[str] = []

    def get(self, key: str) -> Any:
        raw = self._blobs.get(key)
        if raw is None:
            self.missing.append(key)
            raise MissingItem(
                key, "not in the capture (not picklable, over a size cap, or never recorded)"
            )
        try:
            return pickle.loads(raw)  # noqa: S301
        except Exception as exc:  # noqa: BLE001 - a corrupt or incompatible item
            self.missing.append(key)
            raise MissingItem(key, f"could not be loaded ({type(exc).__name__})") from exc

    def data(self, fp: str | None) -> Any:
        if fp is None:
            raise MissingItem("data:None", "the step recorded no data fingerprint")
        return self.get(f"data:{fp}")


def _why_missing(directory: Path, exc: Exception) -> str:
    """The trace's own reason when it could not write the capture, else the exception's type."""
    note = directory / "capture_error.txt"
    if isinstance(exc, FileNotFoundError) and note.is_file():
        return "the trace could not write it: " + note.read_text(encoding="utf-8")[:300]
    return type(exc).__name__


def replay(
    directory: Path,
    plan: ReconstructionPlan,
    tolerance: float,
    *,
    data_checks: bool = False,
    entity_columns: list[str] | None = None,
) -> ReplayResult:
    if plan.kind == "unverifiable":
        return ReplayResult(
            status="unverifiable",
            claimed_score=plan.claimed_value,
            tolerance=tolerance,
            reason="; ".join(plan.reasons) or "no reconstruction plan",
        )
    coverage = Coverage(split_kind=plan.kind, metric=plan.metric)
    try:
        items = CaptureItems(directory)
    except Exception as exc:  # noqa: BLE001
        return _unverifiable(
            plan,
            tolerance,
            coverage,
            f"the capture could not be opened ({_why_missing(directory, exc)})",
        )
    try:
        score = _score(items, plan, coverage)
    except MissingItem as exc:
        coverage.missing_items = sorted(set(items.missing))
        return _unverifiable(plan, tolerance, coverage, f"a needed step was not captured: {exc}")
    except Exception as exc:  # noqa: BLE001 - user code's estimators can raise anything
        return _unverifiable(
            plan, tolerance, coverage, f"the replay raised {type(exc).__name__}: {str(exc)[:200]}"
        )
    claimed = float(plan.claimed_value)  # type: ignore[arg-type]
    diff = abs(score - claimed)
    data = _run_data_checks(items, plan, entity_columns) if data_checks else None
    return ReplayResult(
        status="reproduced" if diff <= tolerance else "diverged",
        replayed_score=score,
        claimed_score=claimed,
        abs_diff=diff,
        tolerance=tolerance,
        reason=None if diff <= tolerance else _diverged_reason(score, claimed, diff),
        coverage=coverage,
        data=data,
    )


def _score(items: CaptureItems, plan: ReconstructionPlan, coverage: Coverage) -> float:
    """One plan's replayed score; for one model per target, the mean over the targets."""
    if plan.targets:
        # Coverage describes the first target; the others would only repeat its steps.
        scores = [
            _score(items, t, coverage if i == 0 else Coverage()) for i, t in enumerate(plan.targets)
        ]
        return float(np.mean(scores))
    return _holdout(items, plan, coverage) if plan.kind == "holdout" else _cv(items, plan, coverage)


def _diverged_reason(score: float, claimed: float, diff: float) -> str:
    return f"the unchanged replay scored {score:.4f}, {diff:.4f} from the claimed {claimed:.4f}"


def _unverifiable(
    plan: ReconstructionPlan, tolerance: float, coverage: Coverage, reason: str
) -> ReplayResult:
    return ReplayResult(
        status="unverifiable",
        claimed_score=plan.claimed_value,
        tolerance=tolerance,
        reason=reason,
        coverage=coverage,
    )


def _holdout(items: CaptureItems, plan: ReconstructionPlan, coverage: Coverage) -> float:
    from sklearn import metrics
    from sklearn.model_selection import train_test_split

    split = items.get(f"split:{plan.split_seq}")
    arrays = [items.data(fp) for fp in split["arrays"]]
    stratify = items.data(split["stratify"]) if split.get("stratify") else None
    parts = train_test_split(
        *arrays,
        test_size=split["test_size"],
        train_size=split["train_size"],
        shuffle=split["shuffle"],
        random_state=split["random_state"],
        stratify=stratify,
    )
    xi, yi = int(plan.x_index), int(plan.y_index)  # type: ignore[arg-type]
    x_train, x_test, y_train, y_test = (
        parts[2 * xi],
        parts[2 * xi + 1],
        parts[2 * yi],
        parts[2 * yi + 1],
    )

    for seq in plan.post_split_seqs:
        step = items.get(f"est:{seq}")["estimator"]
        coverage.post_split_steps.append(type(step).__name__)
        if hasattr(step, "fit_resample"):  # resample the training part only
            x_train, y_train = step.fit_resample(x_train, y_train)
            continue
        x_train = step.fit_transform(x_train, y_train)
        x_test = step.transform(x_test)

    final = items.get(f"est:{plan.final_seq}")["estimator"]
    coverage.final_estimator = type(final).__name__
    final.fit(x_train, y_train)
    metric = getattr(metrics, str(plan.metric))
    if plan.metric in PROBA_METRICS:
        proba = final.predict_proba(x_test)
        predicted = proba[:, 1] if proba.shape[1] == 2 else proba
    else:
        predicted = final.predict(x_test)
    return float(metric(y_test, predicted, **plan.metric_kwargs))


def metric_scorer(plan: ReconstructionPlan) -> Any:
    """The user's own metric call, as a scorer: same function, same arguments, scored on
    probabilities when the metric needs them (binary: the positive class, as the user's
    `proba[:, 1]` does)."""
    from sklearn import metrics

    from app.audit.trace.hooks import METRIC_NAMES

    if plan.metric not in METRIC_NAMES:  # the plan is built from untrusted trace output
        raise ValueError(f"metric {plan.metric!r} is not one edml replays")
    return metrics.make_scorer(
        getattr(metrics, plan.metric),
        response_method="predict_proba" if plan.metric in PROBA_METRICS else "predict",
        **plan.metric_kwargs,
    )


def cv_item(items: CaptureItems, plan: ReconstructionPlan) -> dict[str, Any]:
    """The cross-validation being replayed, in `record_cv`'s shape, whichever way it was written.

    A `cross_val_score` call is captured whole. A hand-written fold loop is captured in parts:
    the splitter and its data at `.split()`, the model at its fit, the metric from the plan.
    """
    if not plan.fold_loop:
        return items.get(f"cv:{plan.split_seq}")
    fold = items.get(f"fold:{plan.split_seq}")
    if not fold.get("y"):
        raise MissingItem(f"fold:{plan.split_seq}", "the loop's .split() was called without y")
    final = items.get(f"est:{plan.final_seq}")["estimator"]
    return {**fold, "estimator": final, "scoring": metric_scorer(plan)}


def _cv(items: CaptureItems, plan: ReconstructionPlan, coverage: Coverage) -> float:
    from sklearn.model_selection import cross_validate

    item = cv_item(items, plan)
    estimator = item["estimator"]
    coverage.final_estimator = type(estimator).__name__
    groups = items.data(item["groups"]) if item.get("groups") else None
    result = cross_validate(
        estimator,
        items.data(item["x"]),
        items.data(item["y"]),
        cv=item["cv"],
        scoring=item["scoring"],
        groups=groups,
    )
    key = (
        "test_score" if "test_score" in result else next(k for k in result if k.startswith("test_"))
    )
    return float(np.mean(result[key]))


def _as_frame(value: Any) -> Any:
    import pandas as pd

    if isinstance(value, pd.DataFrame):
        return value.reset_index(drop=True)
    array = np.asarray(value)
    return pd.DataFrame(array, columns=[f"c{i}" for i in range(array.shape[1])])


def _run_data_checks(
    items: CaptureItems, plan: ReconstructionPlan, entity_columns: list[str] | None
) -> DataChecksResult:
    """Never raises: a data check that crashes must not erase a good replay."""
    import pandas as pd

    from app.audit.analysis.data_checks import plan_folds, run_data_checks

    try:
        if plan.kind == "holdout":
            split = items.get(f"split:{plan.split_seq}")
            arrays = [items.data(fp) for fp in split["arrays"]]
            x, y = _as_frame(arrays[int(plan.x_index)]), arrays[int(plan.y_index)]  # type: ignore[arg-type]
            stratify = items.data(split["stratify"]) if split.get("stratify") else None
            folds = plan_folds(plan, split, None, x, stratify, None)
        else:
            item = cv_item(items, plan)
            x, y = _as_frame(items.data(item["x"])), items.data(item["y"])
            groups = items.data(item["groups"]) if item.get("groups") else None
            folds = plan_folds(plan, {}, item, x, y, groups)
        target = pd.Series(np.asarray(y).ravel())
        return run_data_checks(x, target, folds, entity_columns=entity_columns)
    except Exception as exc:  # noqa: BLE001
        return DataChecksResult(skipped=f"{type(exc).__name__}: {str(exc)[:200]}")
