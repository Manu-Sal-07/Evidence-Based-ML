"""Describe the captured pipeline as plain data, for the reference-pipeline generator.

Worker-side (it reads the capture). What leaves is a validated JSON description: public
sklearn/imblearn class paths and scalar parameters only. No object, no source text and no
string from the notebook other than column names and scalar parameter values, each of which
the generator emits as a quoted literal, never as code.
"""

from __future__ import annotations

import importlib
import inspect
import math
from pathlib import Path
from typing import Any

from app.audit.analysis.interventions import Setup, load_setup
from app.audit.analysis.models import (
    DescribeRequest,
    DescribeResult,
    PipelineDescription,
    SplitDescription,
    StepDescription,
)
from app.audit.reconstruct.replay import CaptureItems

_SCALAR = (str, int, float, bool, type(None))
_PUBLIC_ROOTS = ("sklearn", "imblearn")


def public_path(obj: Any) -> str | None:
    """`sklearn.preprocessing.StandardScaler`, not the private `sklearn.preprocessing._data...`.

    Verified by importing the two-segment module and finding the class there, so a user-defined
    class that merely *claims* an sklearn module is not trusted by name alone.
    """
    cls = type(obj)
    parts = cls.__module__.split(".")
    if parts[0] not in _PUBLIC_ROOTS or len(parts) < 2:
        return None
    for depth in (2, 3):
        module_name = ".".join(parts[:depth])
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        if getattr(module, cls.__name__, None) is cls:
            return f"{module_name}.{cls.__name__}"
    return None


def _params_of(obj: Any) -> dict[str, Any]:
    """Estimators have `get_params`; splitters (KFold, GroupKFold...) do not, so read the
    constructor's own parameter names off the instance."""
    if hasattr(obj, "get_params"):
        return dict(obj.get_params(deep=False))
    names = [n for n in inspect.signature(type(obj).__init__).parameters if n != "self"]
    return {n: getattr(obj, n) for n in names if hasattr(obj, n)}


def describe_step(obj: Any) -> StepDescription | None:
    """`None` when the step cannot be restated faithfully: not a public sklearn/imblearn class,
    or a composite (a parameter that is itself an estimator, such as a ColumnTransformer's
    transformers or a search's estimator), which would be emitted hollow."""
    path = public_path(obj)
    if path is None:
        return None
    params: dict[str, Any] = {}
    omitted: list[str] = []
    for key, value in _params_of(obj).items():
        if isinstance(value, _SCALAR) and not (
            isinstance(value, float) and not math.isfinite(value)
        ):
            params[key] = value
        elif _holds_estimator(value):
            return None
        else:
            omitted.append(key)
    return StepDescription(cls=path, params=params, omitted=omitted)


def _holds_estimator(value: Any) -> bool:
    items = value if isinstance(value, list | tuple) else [value]
    flat = [x for item in items for x in (item if isinstance(item, list | tuple) else [item])]
    return any(hasattr(x, "get_params") and hasattr(x, "fit") for x in flat)


def flatten(obj: Any) -> list[Any]:
    """A Pipeline is its steps, in order. Anything else is itself."""
    steps = getattr(obj, "steps", None)
    if type(obj).__name__.endswith("Pipeline") and isinstance(steps, list):
        return [
            leaf for _, step in steps if step not in (None, "passthrough") for leaf in flatten(step)
        ]
    return [obj]


def _steps(objs: list[Any], undescribed: list[str]) -> list[StepDescription]:
    out = []
    for obj in objs:
        step = describe_step(obj)
        if step is None:
            undescribed.append(type(obj).__name__)
        else:
            out.append(step)
    return out


def describe(directory: Path, request: DescribeRequest) -> DescribeResult:
    try:
        setup: Setup = load_setup(CaptureItems(directory), request.plan)
    except Exception as exc:  # noqa: BLE001 - the capture is untrusted input
        return DescribeResult(reason=f"the pipeline could not be rebuilt: {type(exc).__name__}")
    undescribed: list[str] = []
    splitter = None
    n_splits = None
    if setup.kind == "cv":
        splitter = describe_step(setup.cv)
        n_splits = int(setup.cv.get_n_splits())
    leaves = flatten(setup.final)
    final = describe_step(leaves[-1])
    if final is None:
        undescribed.append(type(leaves[-1]).__name__)
    inner = _steps(leaves[:-1], undescribed)
    return DescribeResult(
        description=PipelineDescription(
            pre=_steps([leaf for step in setup.pre_steps for leaf in flatten(step)], undescribed),
            post=[*_steps(setup.post_steps, undescribed), *inner],
            final=final,
            split=SplitDescription(kind=setup.kind, splitter=splitter, n_splits=n_splits),  # type: ignore[arg-type]
            metric=str(request.plan.metric) if request.plan.metric else None,
            n_rows=len(setup.y),
            columns=[str(c) for c in setup.raw_x.columns][:2000],
            undescribed=undescribed[:20],
        )
    )
