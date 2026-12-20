"""Trace hooks: record what a user's pipeline fits, splits and scores.

This module runs **inside the user's process** (the notebook kernel, or the
script wrapper), never in the CLI or worker parent (ADR-015, ADR-016). It is
the only place in the audit core that touches user objects.

`install()` patches scikit-learn (and xgboost, lightgbm, imbalanced-learn when
they are importable) *in place*, so a later `from sklearn.model_selection
import train_test_split` binds the patched function. That is why the hook is
installed by an explicit first cell / wrapper and not by `sitecustomize` or
`PYTHONSTARTUP`, neither of which is reliable on Windows (ADR-015, Rule 3).

Two invariants the tests pin:

1. **Observation never changes behaviour.** Every wrapper calls the original
   with the original arguments and returns the original result. Describing an
   argument is wrapped in its own try/except: a hook bug costs an event, never
   the user's run.
2. **The log survives a kill.** Each event is one JSON line, flushed on write,
   so a run killed by the time budget leaves a usable partial trace.

An event is written when the call *finishes*, carrying the `seq` reserved when
it *started*; consumers order by `seq`. `depth` is the call nesting at the
moment of the call, which is how a `Pipeline.fit` is told apart from the step
fits it triggers.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import hashlib
import importlib
import inspect
import itertools
import json
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: Methods wrapped on every estimator class. `fit_resample` is imblearn's.
ESTIMATOR_METHODS = (
    "fit",
    "fit_transform",
    "transform",
    "predict",
    "predict_proba",
    "fit_resample",
    "fit_predict",
)

#: sklearn metric functions that a user calls directly. Scorers used through
#: `scoring="roc_auc"` bypass these, and are recorded via the CV helpers.
METRIC_NAMES = (
    "accuracy_score",
    "balanced_accuracy_score",
    "roc_auc_score",
    "average_precision_score",
    "f1_score",
    "precision_score",
    "recall_score",
    "log_loss",
    "matthews_corrcoef",
    "r2_score",
    "mean_squared_error",
    "mean_absolute_error",
    "root_mean_squared_error",
)

_FINGERPRINT_ROWS = 64
_MARK = "_edml_traced"


class _State:
    def __init__(self) -> None:
        self.out: Path | None = None
        self.installed = False
        self.counter = itertools.count()
        self.local = threading.local()
        self.lock = threading.Lock()
        self.start = time.perf_counter()
        self.unhooked: set[str] = set()
        self.seed_offset = 0
        self.capture: Any = None

    @property
    def depth(self) -> int:
        return getattr(self.local, "depth", 0)

    @depth.setter
    def depth(self, value: int) -> None:
        self.local.depth = value


_state = _State()


# --- describing data without keeping it ---------------------------------------


def describe(value: Any) -> dict[str, Any] | None:
    """Shape, column names and a content fingerprint, or None if not tabular.

    The fingerprint hashes the shape plus a fixed, evenly spaced sample of
    rows. It identifies *this data*, not this Python object, so lineage
    survives `.copy()`, `.values` and `pd.concat`, which defeat `id()`
    (ADR-014). The cost is bounded: at most 64 rows are hashed per call.
    """
    try:
        import numpy as np
        import pandas as pd

        if isinstance(value, pd.DataFrame):
            rows, cols = value.shape
            sample = value.iloc[_sample_positions(rows)]
            digest = _digest(f"{rows}x{cols}".encode())
            digest.update(pd.util.hash_pandas_object(sample, index=False).to_numpy().tobytes())
            return {
                "kind": "DataFrame",
                "rows": rows,
                "columns": [str(c) for c in value.columns],
                "fp": digest.hexdigest(),
            }
        if isinstance(value, pd.Series):
            rows = len(value)
            sample = value.iloc[_sample_positions(rows)]
            digest = _digest(f"{rows}".encode())
            digest.update(pd.util.hash_pandas_object(sample, index=False).to_numpy().tobytes())
            return {
                "kind": "Series",
                "rows": rows,
                "columns": [str(value.name)],
                "fp": digest.hexdigest(),
            }
        if isinstance(value, np.ndarray):
            shape = value.shape
            rows = shape[0] if shape else 0
            cols = shape[1] if len(shape) > 1 else 1
            digest = _digest(f"{shape}".encode())
            if rows:
                sample = np.ascontiguousarray(value[_sample_positions(rows)])
                digest.update(sample.tobytes() if sample.dtype != object else repr(sample).encode())
            return {"kind": "ndarray", "rows": rows, "columns": cols, "fp": digest.hexdigest()}
        other_shape = getattr(value, "shape", None)
        if other_shape is not None and len(other_shape) == 2:  # scipy sparse and friends
            return {
                "kind": type(value).__name__,
                "rows": int(other_shape[0]),
                "columns": int(other_shape[1]),
            }
    except Exception:  # noqa: BLE001 - observation must never break the run
        return None
    return None


def _digest(seed: bytes) -> Any:
    """A short, fast, non-cryptographic fingerprint (blake2b, 8 bytes)."""
    return hashlib.blake2b(seed, digest_size=8)


def _sample_positions(rows: int) -> Any:
    import numpy as np

    return np.linspace(0, rows - 1, min(rows, _FINGERPRINT_ROWS)).astype(int) if rows else []


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)[:200]


# --- the event log -------------------------------------------------------------


def _emit(event: dict[str, Any]) -> None:
    out = _state.out
    if out is None:
        return
    try:
        line = json.dumps(event, default=lambda o: repr(o)[:200])
        with _state.lock, out.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
    except Exception:  # noqa: BLE001 - never break the user's run for a log line
        return


def _traced(call: str, original: Callable[..., Any], summarise: Callable[..., dict[str, Any]]):
    """Wrap `original`; `summarise(args, kwargs, result)` builds the event body."""

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        seq = next(_state.counter)
        depth = _state.depth
        started = time.perf_counter()
        _state.depth = depth + 1
        error: str | None = None
        result: Any = None
        try:
            result = original(*args, **kwargs)
            return result
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            _state.depth = depth
            try:
                body = summarise(args, kwargs, result)
            except Exception:  # noqa: BLE001
                body = {}
            event = {
                "seq": seq,
                "depth": depth,
                "call": call,
                "t": round(started - _state.start, 4),
                "ms": round((time.perf_counter() - started) * 1000, 2),
                **body,
            }
            if error:
                event["error"] = error
            _emit(event)
            if depth == 0 and error is None and _state.capture is not None:
                _capture(call, seq, args, kwargs)

    setattr(wrapper, _MARK, True)
    return wrapper


def _capture(call: str, seq: int, args: tuple, kwargs: dict) -> None:
    """Hand a top-level call's arguments to the capture. Never raises."""
    try:
        cap = _state.capture
        if call in ("fit", "fit_transform", "fit_resample", "fit_predict"):
            data = args[1:]
            x = kwargs.get("X", data[0] if data else None)
            y = kwargs.get("y", data[1] if len(data) > 1 else None)
            cap.record_estimator_call(seq, call, args[0], x, y, describe)
        elif call in ("cross_val_score", "cross_validate", "cross_val_predict"):
            merged = dict(kwargs)
            for name, value in zip(("estimator", "X", "y"), args, strict=False):
                merged.setdefault(name, value)
            cap.record_cv(seq, call, merged, merged.get("X"), merged.get("y"), describe)
        elif call == "train_test_split":
            cap.record_split(seq, args, kwargs, describe)
        elif call == "split":
            x = kwargs.get("X", args[1] if len(args) > 1 else None)
            y = kwargs.get("y", args[2] if len(args) > 2 else None)
            groups = kwargs.get("groups", args[3] if len(args) > 3 else None)
            cap.record_fold_split(seq, args[0], x, y, groups, describe)
    except Exception:  # noqa: BLE001 - capture must never break the user's run
        return


# --- summaries -----------------------------------------------------------------


def _estimator_summary(name: str) -> Callable[..., dict[str, Any]]:
    def summarise(args: tuple, kwargs: dict, result: Any) -> dict[str, Any]:
        self = args[0]
        data = args[1:]
        x = kwargs.get("X", data[0] if data else None)
        y = kwargs.get("y", data[1] if len(data) > 1 else None)
        body: dict[str, Any] = {
            "cls": type(self).__name__,
            "module": type(self).__module__,
            "obj": id(self),
            "x": describe(x),
        }
        if y is not None:
            body["y"] = describe(y)
        if name == "fit_resample":
            # A sampler returns (X_resampled, y_resampled).
            if isinstance(result, tuple) and result:
                body["x_out"] = describe(result[0])
                if len(result) > 1:
                    body["y_out"] = describe(result[1])
        elif name in ("fit_transform", "transform"):
            body["x_out"] = describe(result)
        elif name == "fit":
            for attribute in ("best_score_", "best_params_"):
                if hasattr(self, attribute):
                    body[attribute] = _jsonable(getattr(self, attribute))
            if hasattr(self, "get_params"):
                body["params"] = _jsonable(_safe_params(self))
        return body

    return summarise


def _safe_params(estimator: Any) -> dict[str, Any]:
    try:
        return {
            k: (v if isinstance(v, str | int | float | bool | type(None)) else type(v).__name__)
            for k, v in estimator.get_params(deep=False).items()
        }
    except Exception:  # noqa: BLE001
        return {}


def _split_summary(args: tuple, kwargs: dict, result: Any) -> dict[str, Any]:
    return {
        "inputs": [describe(a) for a in args],
        "outputs": [describe(r) for r in result] if isinstance(result, list) else [],
        "test_size": _jsonable(kwargs.get("test_size")),
        "shuffle": _jsonable(kwargs.get("shuffle", True)),
        "stratify": kwargs.get("stratify") is not None,
        "random_state": _jsonable(kwargs.get("random_state")),
    }


def _splitter_summary(args: tuple, kwargs: dict, result: Any) -> dict[str, Any]:
    splitter = args[0]
    x = kwargs.get("X", args[1] if len(args) > 1 else None)
    groups = kwargs.get("groups", args[3] if len(args) > 3 else None)
    return {
        "cls": type(splitter).__name__,
        "obj": id(splitter),
        "x": describe(x),
        "grouped": groups is not None,
        "params": _jsonable(_safe_splitter_params(splitter)),
    }


def _safe_splitter_params(splitter: Any) -> dict[str, Any]:
    return {
        k: _jsonable(getattr(splitter, k))
        for k in ("n_splits", "n_repeats", "shuffle", "random_state", "test_size", "gap")
        if hasattr(splitter, k)
    }


def _cv_summary(args: tuple, kwargs: dict, result: Any) -> dict[str, Any]:
    estimator = kwargs.get("estimator", args[0] if args else None)
    x = kwargs.get("X", args[1] if len(args) > 1 else None)
    y = kwargs.get("y", args[2] if len(args) > 2 else None)
    scores: Any = None
    if isinstance(result, dict):
        scores = {
            k: [float(v) for v in vals] for k, vals in result.items() if k.startswith("test_")
        }
    elif result is not None:
        scores = [float(v) for v in result]
    cv = kwargs.get("cv")
    return {
        "estimator": type(estimator).__name__,
        "x": describe(x),
        "y": describe(y),
        "cv": repr(cv)[:120] if cv is not None else None,
        "scoring": _jsonable(kwargs.get("scoring")),
        "grouped": kwargs.get("groups") is not None,
        "scores": scores,
    }


def _metric_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    from app.audit.trace.model import METRIC_KWARGS  # lazy, like Capture: the kernel stays lean

    return {
        k: kwargs[k]
        for k in METRIC_KWARGS
        if k in kwargs and (kwargs[k] is None or isinstance(kwargs[k], str | int | float | bool))
    }


def _metric_summary(name: str) -> Callable[..., dict[str, Any]]:
    def summarise(args: tuple, kwargs: dict, result: Any) -> dict[str, Any]:
        y_true = kwargs.get("y_true", args[0] if args else None)
        value: Any = None
        try:
            value = float(result)
        except (TypeError, ValueError):
            value = None
        return {
            "metric": name,
            "value": value,
            "y": describe(y_true),
            "kwargs": _metric_kwargs(kwargs),
        }

    return summarise


def _report_summary(args: tuple, kwargs: dict, result: Any) -> dict[str, Any]:
    """`classification_report`'s accuracy row is `accuracy_score(y_true, y_pred)`, so it is
    recorded as that: a report is often the only score a script prints (3 of 11 "no claimed
    score" cases in ADR-034). Computed here with numpy, never through the hooked metric, so no
    second event is emitted. Nothing is claimed when the report's accuracy is not plain
    accuracy: weighted, restricted to some labels, or multilabel (no accuracy row there).
    """
    import numpy as np

    y_true = kwargs.get("y_true", args[0] if args else None)
    y_pred = kwargs.get("y_pred", args[1] if len(args) > 1 else None)
    value: float | None = None
    plain = kwargs.get("sample_weight") is None and kwargs.get("labels") is None
    if plain and y_true is not None and y_pred is not None:
        with contextlib.suppress(Exception):  # a hook must never break the user's run
            t, p = np.asarray(y_true), np.asarray(y_pred)
            if t.ndim == 1 and t.shape == p.shape and len(t):
                value = float(np.mean(t == p))
    return {
        "metric": "accuracy_score",
        "value": value,
        "y": describe(y_true),
        "kwargs": {},
        "via": "classification_report",
    }


# --- seed variation (the one deliberate exception to "observe only") ----------
#
# The stability rerun asks "is the claimed score a lucky seed?". Answering it
# means the run must differ, so with `seed_offset != 0` (and only then) every
# integer `random_state` on an estimator, a splitter or `train_test_split` is
# shifted for the duration of the call and restored afterwards. Offset 0 changes
# nothing, which a test pins. User-written data generation is NOT re-seeded:
# for a real notebook the data comes from a file, and varying it would measure
# something else.


def _shift(value: Any) -> Any:
    if isinstance(value, int) and not isinstance(value, bool):
        return value + _state.seed_offset
    return value


@contextlib.contextmanager
def _shifted(obj: Any):  # noqa: ANN202
    original = getattr(obj, "random_state", None)
    shifted = _shift(original)
    if shifted is original or shifted == original:
        yield
        return
    obj.random_state = shifted
    try:
        yield
    finally:
        obj.random_state = original


def _shifted_iter(obj: Any, generator: Any) -> Any:
    """A generator body runs lazily, long after the wrapper returned, so the
    shift has to wrap each `next()` and not just the call that created it."""
    while True:
        with _shifted(obj):
            try:
                item = next(generator)
            except StopIteration:
                return
        yield item


def _seed_shifted(original: Callable[..., Any], kind: str) -> Callable[..., Any]:
    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if kind == "kwarg":
            if "random_state" in kwargs:
                kwargs["random_state"] = _shift(kwargs["random_state"])
            return original(*args, **kwargs)
        owner = args[0]
        if inspect.isgeneratorfunction(original):
            return _shifted_iter(owner, original(*args, **kwargs))
        with _shifted(owner):
            return original(*args, **kwargs)

    return wrapper


# --- installing ----------------------------------------------------------------


def _patch_attr(
    owner: Any,
    name: str,
    label: str,
    summarise: Callable[..., dict[str, Any]],
    shift: str | None = None,
) -> None:
    original = owner.__dict__.get(name) if inspect.isclass(owner) else getattr(owner, name, None)
    # Skip descriptors such as sklearn's `available_if`: replacing one with a
    # plain function would make `hasattr(pipe, "predict_proba")` lie.
    if original is None or not inspect.isfunction(original) or getattr(original, _MARK, False):
        return
    inner = _seed_shifted(original, shift) if shift and _state.seed_offset else original
    setattr(owner, name, _traced(label, inner, summarise))


def _patch_function(
    modules: tuple[Any, ...],
    name: str,
    summarise: Callable[..., dict[str, Any]],
    shift: str | None = None,
) -> None:
    """Wrap a module-level function ONCE and install that one wrapper everywhere it is exported.

    joblib sends functions to worker processes by pickling them, and pickle stores a function by
    reference (module + name) only when looking that name up in its home module returns the very
    same object; otherwise cloudpickle pickles it by value, closure and all, and the hooks'
    thread-local state cannot be pickled. With one wrapper per module, `cross_val_predict` sent by
    `StackingClassifier(n_jobs=-1)` failed exactly that way on a real notebook (2026-12-19), and so
    would any scorer built from a metric. One shared wrapper, also installed in the function's home
    module (`functools.wraps` gives it that module and name), pickles by reference; a worker, which
    never installed the hooks, unpickles the original function.
    """
    original = getattr(modules[0], name, None)
    if original is None or not inspect.isfunction(original) or getattr(original, _MARK, False):
        return
    inner = _seed_shifted(original, shift) if shift and _state.seed_offset else original
    wrapper = _traced(name, inner, summarise)
    home = sys.modules.get(original.__module__)
    for module in (*modules, *([home] if home is not None else [])):
        if getattr(module, name, None) is original:
            setattr(module, name, wrapper)


#: Only classes from these libraries are patched. Walking the MRO reaches
#: mixins (`TransformerMixin.fit_transform`), which is needed, but must stop
#: short of `object` and of anything the user or a third party defined.
_PATCHABLE_PREFIXES = ("sklearn.", "xgboost.", "lightgbm.", "catboost.", "imblearn.")


def _patch_defining_class(
    cls: type, method: str, summarise: Callable[..., dict[str, Any]], shift: str | None = None
) -> None:
    """Patch `method` on the class that *defines* it, found through the MRO.

    Patching only `cls.__dict__` misses inherited methods: `StandardScaler`
    gets `fit_transform` from `TransformerMixin`, and every imblearn sampler
    gets `fit_resample` from `BaseSampler`. Wrapping the definer once covers
    every subclass, and `type(self)` in the event still names the real class.
    """
    for owner in cls.__mro__:
        if method in owner.__dict__:
            if owner.__module__.startswith(_PATCHABLE_PREFIXES):
                _patch_attr(owner, method, method, summarise, shift)
            return


def _estimator_classes() -> list[type]:
    classes: list[type] = []
    from sklearn.utils import all_estimators

    classes.extend(cls for _, cls in all_estimators())
    # Pipeline-like containers are estimators too, but all_estimators() covers them.
    for modname, names in (
        ("xgboost.sklearn", ("XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor")),
        ("lightgbm.sklearn", ("LGBMClassifier", "LGBMRegressor", "LGBMRanker")),
        ("catboost.core", ("CatBoostClassifier", "CatBoostRegressor")),
    ):
        with contextlib.suppress(Exception):  # optional library, absent or broken
            module = __import__(modname, fromlist=list(names))
            classes.extend(getattr(module, n) for n in names if hasattr(module, n))
    with contextlib.suppress(Exception):
        from imblearn.utils.testing import all_estimators as imb_all  # type: ignore[import-untyped]

        classes.extend(cls for _, cls in imb_all())
    # ...and never ONLY that: `imblearn.utils.testing` is a test helper, and in imbalanced-learn
    # 0.10 it imports pytest at module level, so without pytest installed the line above raises,
    # the suppress swallows it, and not one sampler is traced. Found on a real notebook
    # (2026-12-17): `RandomOverSampler().fit_resample` on every row before the split came back
    # TRUSTWORTHY, because the leak was invisible. The public modules need no test dependency.
    from sklearn.base import BaseEstimator

    for modname in _IMBLEARN_MODULES:
        with contextlib.suppress(ImportError):  # imblearn absent: nothing to trace
            module = importlib.import_module(modname)
            classes.extend(
                cls
                for _, cls in inspect.getmembers(module, inspect.isclass)
                # Abstract bases are excluded: concrete samplers reach them through the MRO
                # anyway, and patching `SamplerMixin` as well would log every resample twice
                # (`BaseSampler.fit_resample` calls up to it).
                if cls.__module__.startswith("imblearn.")
                and not inspect.isabstract(cls)
                and issubclass(cls, BaseEstimator)  # not helpers such as ArraysTransformer
            )
    return classes


#: Where imbalanced-learn's public estimators live (stable since 0.4).
_IMBLEARN_MODULES = (
    "imblearn.base",
    "imblearn.over_sampling",
    "imblearn.under_sampling",
    "imblearn.combine",
    "imblearn.ensemble",
    "imblearn.pipeline",
)


#: Written beside the trace when the capture could not be written, with the reason.
CAPTURE_ERROR_NAME = "capture_error.txt"


def finalize() -> None:
    """Write the capture artifact. Idempotent; also registered with `atexit`,
    so a notebook whose last cell failed still leaves one."""
    capture, _state.capture = _state.capture, None
    if capture is None:
        return
    try:
        capture.finalize()
    except BaseException as exc:  # noqa: BLE001 - never turn a finished run into a failed one
        # ...but never lose the reason either: without it a missing capture reads as a bare
        # FileNotFoundError downstream (found on a real notebook, 2026-12-17).
        with contextlib.suppress(Exception):
            (capture.directory / CAPTURE_ERROR_NAME).write_text(
                f"{type(exc).__name__}: {exc}"[:500], encoding="utf-8"
            )


def install(out: str | os.PathLike[str] | None = None, seed_offset: int = 0) -> None:
    """Patch the ML libraries and start logging to `out` (JSON lines).

    Safe to call twice. `out` defaults to `$EDML_TRACE_OUT`. Without either,
    hooks are installed but events are dropped, which is what a bare
    `import ... ; install()` in a notebook run outside the audit does.
    """
    target = out if out is not None else os.environ.get("EDML_TRACE_OUT")
    if target:
        _state.out = Path(target)
    if _state.installed:
        return
    _state.installed = True
    _state.seed_offset = seed_offset
    if _state.out is not None:
        from app.audit.trace.capture import Capture

        _state.capture = Capture(_state.out.parent)
        atexit.register(finalize)
    _state.start = time.perf_counter()

    import sklearn.metrics as sk_metrics
    import sklearn.model_selection as sk_model_selection
    from sklearn.model_selection import _split as sk_split

    _patch_function((sk_model_selection, sk_split), "train_test_split", _split_summary, "kwarg")
    for func in ("cross_val_score", "cross_validate", "cross_val_predict"):
        _patch_function((sk_model_selection,), func, _cv_summary)

    for name in METRIC_NAMES:
        if hasattr(sk_metrics, name):
            _patch_function((sk_metrics,), name, _metric_summary(name))
    if hasattr(sk_metrics, "classification_report"):
        _patch_function((sk_metrics,), "classification_report", _report_summary)

    for cls in _estimator_classes():
        for method in ESTIMATOR_METHODS:
            _patch_defining_class(cls, method, _estimator_summary(method), "attr")

    # Splitter objects: `.split` is a generator function, so it is logged when
    # created. That is enough to know which splitter ran, on what data, grouped
    # or not; the per-fold index arrays are not needed to reconstruct.
    # Patched on the class that *defines* `split`, found through the MRO, like the
    # estimator methods: `KFold` and `RepeatedStratifiedKFold` inherit theirs, so patching
    # only `cls.__dict__` left the two commonest splitters untraced.
    for _, splitter_cls in inspect.getmembers(sk_model_selection, inspect.isclass):
        owner = next((c for c in splitter_cls.__mro__ if "split" in c.__dict__), None)
        original = owner.__dict__.get("split") if owner is not None else None
        if (
            owner is not None
            and owner.__module__.startswith("sklearn.model_selection")
            and inspect.isfunction(original)
            and not getattr(original, _MARK, False)
        ):
            inner = _seed_shifted(original, "attr") if _state.seed_offset else original
            owner.split = _traced("split", inner, _splitter_summary)  # type: ignore[attr-defined]

    _emit(
        {"seq": -1, "depth": 0, "call": "install", "pid": os.getpid(), "seed_offset": seed_offset}
    )
    # A repository with its own `app` package shares the name with edml's (ADR-035 follow-up).
    from app.audit.trace.repository_app import merge_repository_app

    with contextlib.suppress(Exception):  # never break the user's run; their import fails alone
        merge_repository_app()
