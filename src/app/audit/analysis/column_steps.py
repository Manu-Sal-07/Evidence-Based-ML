"""Steps whose output was assigned into the frame before the split (ADR-025).

`df["Geography"] = enc.fit_transform(df["Geography"])` fits on every row, test rows included,
and writes the result into a column of a bigger frame. The trace's fingerprints cannot follow
that write, so until this module the hypothesis was raised and never tested.

The link is made by *value*, here in the sandbox, where the captured data is: a candidate chain
from the plan is refitted on all rows, and it is used only if its output **is** some of the
model's input columns, exactly and unambiguously. That check is also the proof that rewriting
those columns reproduces the user's own frame, so the unchanged run and the user's run agree.

Moving the chain into the folds then means: fit it on the training fold only, transform every
row, write the columns, and only then fit the model. `LabelEncoder` meets categories that the
training fold never saw; they get the code -1. That is part of the *fix* being measured (what a
fold-safe encoder does), not a change to the user's own run, which is never altered.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

#: Floats must agree this closely to count as the same column.
_RTOL = 1e-9
_ATOL = 1e-12


@dataclass(frozen=True)
class ColumnChain:
    """One verified chain: unfitted steps, their captured input, the columns it wrote."""

    steps: tuple[Any, ...]
    targets: tuple[np.ndarray | None, ...]  # each step's y, when it was fitted with one
    inp: Any
    columns: tuple[Any, ...]
    #: Per step: densify its input first (the user wrote `.toarray()` between two steps).
    dense: tuple[bool, ...] = ()
    #: Fit with `fit_transform` rather than `fit` then `transform`. Not the same numbers for
    #: every step (randomized PCA differs by ~1e-2), so the mode that reproduces the user's
    #: own columns is the one used, and the same mode is used inside the folds.
    joint: bool = True


def resolve(
    chains: tuple[tuple[int, ...], ...],
    items: Any,
    frame: pd.DataFrame,
    fresh: Callable[[Any, int], Any],
) -> tuple[list[ColumnChain], list[str]]:
    """The chains whose output is found among `frame`'s columns, plus why the others are not.

    Never raises: a chain that cannot be refitted or located is left out with a reason, and
    the caller decides whether anything is left to move.
    """
    found: list[ColumnChain] = []
    why: list[str] = []
    claimed: set[Any] = set()
    loaded: list[tuple[tuple[int, ...], ColumnChain]] = []
    for seqs in chains:
        try:
            chain = _load(seqs, items)
        except Exception as exc:  # noqa: BLE001 - a corrupt or missing item
            why.append(f"steps {list(seqs)}: could not be loaded ({type(exc).__name__})")
            continue
        if chain is None:
            why.append(f"steps {list(seqs)}: their input was not captured")
            continue
        loaded.append((seqs, chain))
    used: set[int] = set()
    for i, (seqs, chain) in enumerate(loaded):
        if i in used:
            continue
        label = list(seqs)
        while True:
            try:
                located = _place(chain, frame, claimed, fresh)
            except Exception as exc:  # noqa: BLE001 - user steps can raise anything
                why.append(f"steps {label}: refitting raised {type(exc).__name__}")
                break
            if located is not None:
                claimed.update(located.columns)
                found.append(located)
                break
            # Not in the frame itself: perhaps fed, densified, into a later step (`.toarray()`
            # between TF-IDF and PCA breaks the fingerprint link the plan used).
            j = _consumer(chain, loaded, used, i, fresh)
            if j is None:
                why.append(f"steps {label}: their output is not among the model's input columns")
                break
            used.add(j)
            later_seqs, later = loaded[j]
            label += list(later_seqs)
            chain = ColumnChain(
                chain.steps + later.steps,
                chain.targets + later.targets,
                chain.inp,
                (),
                dense=_flags(chain) + (True,) + _flags(later)[1:],
            )
    return found, why


def _flags(chain: ColumnChain) -> tuple[bool, ...]:
    return chain.dense or (False,) * len(chain.steps)


def _place(
    chain: ColumnChain, frame: pd.DataFrame, taken: set[Any], fresh: Callable[[Any, int], Any]
) -> ColumnChain | None:
    """`chain` with the columns it wrote and the fit mode that reproduces them, else None."""
    rows = np.arange(_rows(chain.inp))
    for joint in (True, False):
        candidate = replace(chain, joint=joint)
        out = _dense(_fit_transform_all(candidate, rows, fresh, 0)[0])
        columns = _locate(out, frame, taken)
        if columns is not None:
            return replace(candidate, columns=tuple(columns))
    return None


def _consumer(
    chain: ColumnChain,
    loaded: list[tuple[tuple[int, ...], ColumnChain]],
    used: set[int],
    after: int,
    fresh: Callable[[Any, int], Any],
) -> int | None:
    """The later chain whose captured input *is* this chain's output, made dense."""
    out = _dense(_fit_transform_all(chain, np.arange(_rows(chain.inp)), fresh, 0)[0])
    for j in range(after + 1, len(loaded)):
        if j in used:
            continue
        inp = loaded[j][1].inp
        if isinstance(inp, pd.DataFrame | pd.Series) or not hasattr(inp, "shape"):
            continue
        dense = _dense(inp)
        if dense.shape == out.shape and np.allclose(
            dense.astype(float), out.astype(float), rtol=_RTOL, atol=_ATOL
        ):
            return j
    return None


def apply_in_fold(
    chains: list[ColumnChain],
    x: pd.DataFrame,
    train: np.ndarray,
    fresh: Callable[[Any, int], Any],
    repeat: int,
) -> pd.DataFrame:
    """`x` with every chain refitted on the training rows only and its columns rewritten."""
    out = x.copy()
    for chain in chains:
        values = _dense(_fit_transform_all(chain, train, fresh, repeat)[0])
        for j, column in enumerate(chain.columns):
            if column in out.columns:  # a DROP_COLUMN variant may have removed it
                out[column] = values[:, j]
    return out


# --- internals -----------------------------------------------------------------------------


def _load(seqs: tuple[int, ...], items: Any) -> ColumnChain | None:
    entries = [items.get(f"est:{s}") for s in seqs]
    if not entries[0].get("x"):
        return None
    targets = tuple(np.asarray(items.data(e["y"])).ravel() if e.get("y") else None for e in entries)
    return ColumnChain(
        steps=tuple(e["estimator"] for e in entries),
        targets=targets,
        inp=items.data(entries[0]["x"]),
        columns=(),
    )


def _fit_transform_all(
    chain: ColumnChain, fit_rows: np.ndarray, fresh: Callable[[Any, int], Any], repeat: int
) -> tuple[Any, list[Any]]:
    """Fit each step on `fit_rows` of its input, then transform *every* row through it."""
    current = chain.inp
    fitted: list[Any] = []
    dense = _flags(chain)
    every = bool(np.array_equal(fit_rows, np.arange(_rows(current))))
    for step, target, densify in zip(chain.steps, chain.targets, dense, strict=True):
        if densify:
            current = _dense(current)
        model = fresh(step, repeat)
        subset = _take(current, fit_rows)
        if _is_label_encoder(model):
            model.fit(np.asarray(subset).ravel())
            current = _transform(model, current)
        else:
            y = None if target is None else target[fit_rows]
            if chain.joint:
                # What a fold-safe notebook writes: fit_transform on the training rows,
                # transform on the rest.
                args = (subset,) if y is None else (subset, y)
                fit_out = model.fit_transform(*args)
                if every:
                    current = fit_out
                else:
                    current = _overwrite(model.transform(current), fit_rows, fit_out)
            else:
                model.fit(*((subset,) if y is None else (subset, y)))
                current = model.transform(current)
        fitted.append(model)
    return current, fitted


def _overwrite(values: Any, rows: np.ndarray, fit_out: Any) -> Any:
    if hasattr(values, "tolil"):  # sparse: rebuild densely only if needed by the next step
        values = values.tolil()
        values[rows] = fit_out
        return values.tocsr()
    values = np.array(values, copy=True)
    values[rows] = np.asarray(fit_out)
    return values


def _transform(model: Any, values: Any) -> Any:
    if not _is_label_encoder(model):
        return model.transform(values)
    # Fold-safe encoding: a category unseen in the training fold gets -1 instead of raising.
    codes = {label: i for i, label in enumerate(model.classes_)}
    return np.array([codes.get(v, -1) for v in np.asarray(values).ravel()])


def _is_label_encoder(model: Any) -> bool:
    return type(model).__name__ == "LabelEncoder" and type(model).__module__.startswith("sklearn")


def _locate(out: np.ndarray, frame: pd.DataFrame, taken: set[Any]) -> list[Any] | None:
    """The frame column equal to each output column, or None if any is missing or ambiguous."""
    if out.shape[0] != len(frame):
        return None
    columns: list[Any] = []
    for j in range(out.shape[1]):
        matches = [
            c
            for c in frame.columns
            if c not in taken and c not in columns and _same(frame[c].to_numpy(), out[:, j])
        ]
        if len(matches) != 1:
            return None
        columns.append(matches[0])
    return columns


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    try:
        fa, fb = a.astype(float), b.astype(float)
    except (TypeError, ValueError):
        return bool(np.array_equal(a.astype(str), b.astype(str)))
    if np.unique(fb).size < 2:
        return False  # a constant column matches too much to identify anything
    return bool(np.allclose(fa, fb, rtol=_RTOL, atol=_ATOL, equal_nan=True))


def _dense(values: Any) -> np.ndarray:
    if hasattr(values, "toarray"):
        values = values.toarray()
    array = np.asarray(values)
    return array.reshape(-1, 1) if array.ndim == 1 else array


def _rows(values: Any) -> int:
    return int(values.shape[0]) if hasattr(values, "shape") else len(values)


def _take(values: Any, index: np.ndarray) -> Any:
    if isinstance(values, pd.DataFrame | pd.Series):
        return values.iloc[index]
    if isinstance(values, list):
        return [values[i] for i in index]
    return values[index]
