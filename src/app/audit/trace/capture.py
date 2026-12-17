"""The capture artifact: what reconstruction needs from the user's process.

Runs **inside the user's process**, next to `hooks.py`. It keeps references to
the data the user's estimators were fitted on and *unfitted clones* of the
estimators themselves, then writes two files at exit:

- `capture.pkl`: a pickled `dict[str, bytes]`, each value one separately
  pickled item, so a single unpicklable object (a lambda inside a
  `FunctionTransformer`, say) costs that item and not the whole capture.
- `capture_index.json`: plain JSON describing the items. **This is the only
  part of the capture the parent process ever reads.**

`capture.pkl` is unpickled only inside a sandbox (ADR-015, Rule 1): the
analysis worker locally, the container with `--docker`. A pickle written by
hostile code runs that code when loaded, so nothing in the CLI or worker
parent may call `pickle.load` on it; `tests/security` enforces that.

Why *unfitted* clones: a fitted estimator is larger and carries the very
state (fit on all rows) an intervention exists to remove. `sklearn.clone`
rebuilds an estimator from its constructor parameters alone.
"""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from typing import Any

#: Frames larger than this are subsampled, with a seed, and flagged in the index.
MAX_ROWS = 250_000
#: Total cells (rows x columns) across all kept frames. About 400 MB of float64.
MAX_CELLS = 50_000_000
#: Distinct datasets kept. A notebook that builds a new frame per loop
#: iteration must not turn the capture into a copy of its heap.
MAX_DATASETS = 24
INDEX_NAME = "capture_index.json"
ARTIFACT_NAME = "capture.pkl"
FORMAT_VERSION = 1


class Capture:
    def __init__(self, directory: Path) -> None:
        self._dir = directory
        # fingerprint -> (first seq, object). Keyed by content fingerprint so
        # the same frame passed to ten calls is stored once.
        self._data: dict[str, tuple[int, Any]] = {}
        self._items: list[tuple[str, str, int, Any]] = []  # (key, kind, seq, payload)
        self._dropped = 0

    @property
    def directory(self) -> Path:
        return self._dir

    # --- recording (called from hooks, depth-0 calls only) -------------------

    def _keep_data(self, seq: int, value: Any, describe: Any) -> str | None:
        info = describe(value)
        if info is None or "fp" not in info:
            return None
        fp = str(info["fp"])
        if fp not in self._data:
            if len(self._data) >= MAX_DATASETS:
                self._dropped += 1
                return None
            self._data[fp] = (seq, value)
        return fp

    def record_estimator_call(
        self, seq: int, call: str, estimator: Any, x: Any, y: Any, describe: Any
    ) -> None:
        from sklearn.base import clone

        try:
            unfitted = clone(estimator)
        except Exception as exc:  # noqa: BLE001 - a non-clonable estimator is data, not a crash
            self._items.append((f"est:{seq}", "estimator", seq, _Failure(f"clone failed: {exc!r}")))
            return
        self._items.append(
            (
                f"est:{seq}",
                "estimator",
                seq,
                {
                    "call": call,
                    "estimator": unfitted,
                    "x": self._keep_data(seq, x, describe),
                    "y": self._keep_data(seq, y, describe),
                },
            )
        )

    def record_cv(
        self, seq: int, call: str, kwargs: dict[str, Any], x: Any, y: Any, describe: Any
    ) -> None:
        from sklearn.base import clone

        try:
            estimator = clone(kwargs["estimator"]) if "estimator" in kwargs else None
            cv = copy.deepcopy(kwargs.get("cv"))
        except Exception as exc:  # noqa: BLE001
            self._items.append((f"cv:{seq}", "cv", seq, _Failure(f"copy failed: {exc!r}")))
            return
        self._items.append(
            (
                f"cv:{seq}",
                "cv",
                seq,
                {
                    "call": call,
                    "estimator": estimator,
                    "cv": cv,
                    "scoring": kwargs.get("scoring"),
                    "x": self._keep_data(seq, x, describe),
                    "y": self._keep_data(seq, y, describe),
                    "groups": self._keep_data(seq, kwargs.get("groups"), describe),
                },
            )
        )

    def record_fold_split(
        self, seq: int, splitter: Any, x: Any, y: Any, groups: Any, describe: Any
    ) -> None:
        """A top-level `splitter.split(X, y, groups)`: the start of a hand-written fold loop.

        Stored in the same shape as `record_cv` minus the estimator and scoring, which the
        loop's own fit and metric calls supply (`reconstruct.plan`), so the replay, the
        interventions and the data checks reuse the cross-validation path unchanged.
        """
        try:
            cv = copy.deepcopy(splitter)
        except Exception as exc:  # noqa: BLE001
            self._items.append((f"fold:{seq}", "fold", seq, _Failure(f"copy failed: {exc!r}")))
            return
        self._items.append(
            (
                f"fold:{seq}",
                "fold",
                seq,
                {
                    "call": "split",
                    "cv": cv,
                    "x": self._keep_data(seq, x, describe),
                    "y": self._keep_data(seq, y, describe),
                    "groups": self._keep_data(seq, groups, describe),
                },
            )
        )

    def record_split(
        self, seq: int, arrays: tuple[Any, ...], kwargs: dict[str, Any], describe: Any
    ) -> None:
        stratify = kwargs.get("stratify")
        self._items.append(
            (
                f"split:{seq}",
                "split",
                seq,
                {
                    "arrays": [self._keep_data(seq, a, describe) for a in arrays],
                    "stratify": self._keep_data(seq, stratify, describe),
                    "test_size": kwargs.get("test_size"),
                    "train_size": kwargs.get("train_size"),
                    "shuffle": kwargs.get("shuffle", True),
                    "random_state": kwargs.get("random_state"),
                },
            )
        )

    # --- writing --------------------------------------------------------------

    def finalize(self) -> None:
        blobs: dict[str, bytes] = {}
        index: list[dict[str, Any]] = []
        subsampled: dict[str, int] = {}
        cells = 0

        for fp, (seq, value) in sorted(self._data.items(), key=lambda kv: kv[1][0]):
            value, original_rows = _cap_rows(value)
            size = _cells(value)
            if cells + size > MAX_CELLS:
                self._dropped += 1
                index.append(
                    {"key": f"data:{fp}", "kind": "data", "seq": seq, "error": "over size cap"}
                )
                continue
            cells += size
            if original_rows is not None:
                subsampled[fp] = original_rows
            _store(blobs, index, f"data:{fp}", "data", seq, value)

        for key, kind, seq, payload in self._items:
            if isinstance(payload, _Failure):
                index.append({"key": key, "kind": kind, "seq": seq, "error": payload.reason})
                continue
            _store(blobs, index, key, kind, seq, payload)

        (self._dir / ARTIFACT_NAME).write_bytes(pickle.dumps(blobs, protocol=4))
        (self._dir / INDEX_NAME).write_text(
            json.dumps(
                {
                    "version": FORMAT_VERSION,
                    "items": index,
                    "subsampled": subsampled,
                    "dropped_for_size": self._dropped,
                }
            ),
            encoding="utf-8",
        )


class _Failure:
    def __init__(self, reason: str) -> None:
        self.reason = reason


def _store(
    blobs: dict[str, bytes],
    index: list[dict[str, Any]],
    key: str,
    kind: str,
    seq: int,
    payload: Any,
) -> None:
    try:
        data = pickle.dumps(payload, protocol=4)
    except Exception as exc:  # noqa: BLE001 - lambdas, open files, GPU objects
        index.append(
            {"key": key, "kind": kind, "seq": seq, "error": f"not picklable: {type(exc).__name__}"}
        )
        return
    blobs[key] = data
    index.append({"key": key, "kind": kind, "seq": seq, "bytes": len(data), "error": None})


def _cells(value: Any) -> int:
    shape = getattr(value, "shape", None)
    if not shape:
        return 0
    total = 1
    for dim in shape:
        total *= int(dim)
    return total


def _cap_rows(value: Any) -> tuple[Any, int | None]:
    """Subsample to `MAX_ROWS`, deterministically. Returns the original row
    count when it did so, so the report can say the audit ran on a sample."""
    import numpy as np

    shape = getattr(value, "shape", None)
    if not shape or shape[0] <= MAX_ROWS:
        return value, None
    chosen = np.sort(np.random.default_rng(0).choice(shape[0], MAX_ROWS, replace=False))
    if hasattr(value, "iloc"):
        return value.iloc[chosen], int(shape[0])
    return value[chosen], int(shape[0])
