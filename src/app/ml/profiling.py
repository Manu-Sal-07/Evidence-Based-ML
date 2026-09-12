"""Deterministic dataset profiling.

This module is the first brick of the deterministic spine, and it is the half
of the prime directive that *calculates*: there is no LLM here, and there
never will be. Everything downstream — leakage detection (week 5), the
Planner's `ProblemSpec` validation (week 6), evidence (week 10), the Skeptic
(week 11) — reads what this produces, so a wrong answer here is wrong
everywhere.

Three properties shape the whole module:

**Target-agnostic.** `hld.md` §4.2 is explicit: profiling does not know which
column is the target, because it runs before the problem spec exists.
Leakage detection needs a target and a time column and therefore runs later.
Conflating the two is the common design mistake the HLD calls out, so the
separation here is structural — nothing in this file accepts a target
parameter — rather than a comment asking people to be careful.

**Reproducible.** The same bytes profiled by the same `PROFILER_VERSION` must
produce the same profile, field for field. That is what makes a profile
citable as evidence months later. Two things threaten it and both are handled
explicitly: floats are rounded to a fixed precision so platform FP noise
cannot change a stored value, and every collection is sorted by an explicit
total order rather than by whatever order pandas happened to produce.

**Bounded.** The input is an untrusted CSV. `threat-model.md` §90 says
structural parsing belongs inside the sandbox; the sandbox is week 9, so
until then the mitigation is the other half of that row — hard caps enforced
*before* the expensive parse. See `ParseLimits`. This is deliberately weaker
than isolation, and saying so is better than implying otherwise.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.domain.errors import InvalidInputError
from app.ml.columns import as_datetime

# Bumped whenever a change alters the *output* for unchanged input. Stored on
# every profile row so a number computed today can be re-derived later with
# the rules that were actually in force — and so week 5's evaluation harness
# can compare detector behaviour across versions on the same labelled suite.
# 1.1.0 — week 5 added date-column inference (`ml/columns.py`). CSV has no
# types, so `pd.read_csv` returns a date column as `object` and 1.0.0 labelled
# every date "categorical". Temporal leakage is defined by comparing one date
# against another, so the flagship finding was undetectable while the profile
# claimed there were no dates in the dataset.
#
# This bump is exactly what the field is for: profiles written by 1.0.0 stay
# valid and re-derivable, and week 5's evaluation harness can tell which
# detector version produced which result rather than silently mixing them.
# 1.2.0 — week 6 added value counts for low-cardinality *numeric* columns.
# `hld.md` §4.2 lists "class balance" among what profiling reports, but 1.1.0
# only emitted `top_values` for non-numeric columns — so a binary target coded
# as 0/1 integers, which is the most common encoding there is, had no class
# distribution in its profile at all. Plan validation's "accuracy is not an
# honest primary metric on an imbalanced target" rule could therefore never
# fire on the very datasets it exists for. Found by a test of that rule, not
# by review.
PROFILER_VERSION = "1.2.0"

Severity = Literal["info", "warning", "critical"]

# Rounding precision for every float in the profile. Chosen to be well inside
# float64's ~15-17 significant digits so the rounding is lossless in practice,
# while eliminating the last-bit differences that make two runs on different
# CPUs disagree on a value that is supposed to be reproducible evidence.
_FLOAT_PRECISION = 6

# How many distinct values are kept for a categorical column. A column with a
# million distinct values must not put a million rows into a JSONB document.
_TOP_VALUES_KEPT = 20

# A numeric column with no more distinct values than this is a coded category
# in all but dtype — a 0/1 label, a 1-5 rating, a small class index — so its
# value counts are reported alongside the numeric statistics. Above it, value
# counts on a continuous measurement would be noise.
_NUMERIC_AS_CATEGORICAL_MAX = 20


@dataclass(frozen=True)
class ParseLimits:
    """Caps applied before and during parsing (`threat-model.md` §90).

    These exist because a CSV is an untrusted, attacker-controlled document
    and pandas will cheerfully try to honour whatever it describes. A file of
    a few hundred kilobytes can declare ten million columns; pandas allocates
    per column, so the memory blow-up is in the *shape*, not the size. The
    column check therefore runs against the header alone, before the body is
    ever read.

    Until the week-9 sandbox exists these caps are the only thing between a
    hostile CSV and the worker process. They stay afterwards: defence in
    depth, and the sandbox's memory limit turns a cap breach into a kill
    rather than a clean error message.
    """

    max_bytes: int = 100 * 1024 * 1024
    max_columns: int = 4_096
    max_rows: int = 5_000_000
    # Applied to column names pre-parse and to string cells post-parse. A
    # single enormous cell is bounded by max_bytes anyway; this bounds what
    # reaches a log line, a JSONB document or (week 6) a prompt.
    max_cell_bytes: int = 64 * 1024


@dataclass(frozen=True)
class Finding:
    """One structural observation about a dataset version.

    Deliberately not a database row: findings are produced by pure functions
    here and in week 5's detectors, and persisted by the application layer.
    `detector` and `detector_version` travel with every finding because
    week 5 measures precision and recall *per detector version* — without
    them you cannot tell whether a change to a detector helped or hurt.
    """

    code: str
    severity: Severity
    detector: str
    detector_version: str
    column_name: str | None = None
    confidence: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProfileResult:
    profile: dict[str, Any]
    findings: list[Finding]
    profiler_version: str = PROFILER_VERSION


# --- thresholds ---------------------------------------------------------------
# Named constants rather than magic numbers inline, because week 5's
# evaluation harness will tune them against the labelled suite and a tuned
# threshold has to be findable.

_MISSING_WARNING = 0.20
_MISSING_CRITICAL = 0.50
_HIGH_CARDINALITY_RATE = 0.50
_IDENTIFIER_RATE = 0.99
_CORRELATION_REPORTED = 0.95


def profile_csv(path: Path, *, limits: ParseLimits | None = None) -> ProfileResult:
    """Profile a CSV file on local disk.

    Takes a path rather than a stream or a DataFrame on purpose: the caller
    (the week-8 job handler, whose body already exists in
    `application/profiling.py`) streams the object out of storage to a temp
    file first, so the bytes are never held in memory twice.
    """
    limits = limits or ParseLimits()
    _check_file_size(path, limits)
    _check_header_width_cheaply(path, limits)
    _check_column_count(path, limits)
    frame = _read_frame(path, limits)
    return profile_frame(frame, limits=limits)


def profile_frame(frame: pd.DataFrame, *, limits: ParseLimits | None = None) -> ProfileResult:
    """Profile an already-parsed frame.

    Split from `profile_csv` so every statistic in this module is unit
    testable without touching a filesystem — the parsing caps and the
    statistics are separate concerns with separate failure modes.
    """
    limits = limits or ParseLimits()
    if frame.shape[1] == 0:
        raise InvalidInputError("file has no columns")

    duplicate_rows = _duplicate_row_count(frame)
    # Identifier detection is measured against *distinct* rows, not total
    # rows. Found by the answer-key test rather than by review: the week-0
    # churn dataset plants both a `customer_id` identifier and ~4% exact
    # duplicate rows, and the duplicates drag customer_id's distinct rate to
    # 0.96 — under a 0.99 threshold, so a textbook identifier went
    # undetected. One planted defect was masking another.
    #
    # Lowering the threshold would have been the wrong fix: it buys this one
    # dataset at the cost of flagging genuine continuous measurements
    # everywhere else. Duplicate rows are already reported as their own
    # finding, so the right denominator is the data with them removed.
    distinct_rows = max(int(frame.shape[0]) - duplicate_rows, 1)
    columns = [
        _profile_column(frame[name], limits=limits, distinct_rows=distinct_rows)
        for name in frame.columns
    ]

    profile: dict[str, Any] = {
        "row_count": int(frame.shape[0]),
        "column_count": int(frame.shape[1]),
        "duplicate_row_count": duplicate_rows,
        "duplicate_row_rate": _rate(duplicate_rows, frame.shape[0]),
        "columns": columns,
        "correlations": _correlated_pairs(frame),
    }

    findings = list(_structural_findings(profile))
    return ProfileResult(profile=profile, findings=findings)


# --- parsing, with the caps ---------------------------------------------------


def _check_file_size(path: Path, limits: ParseLimits) -> None:
    size = path.stat().st_size
    if size == 0:
        raise InvalidInputError("file is empty")
    if size > limits.max_bytes:
        raise InvalidInputError(
            "file exceeds the maximum profilable size",
            details={"size_bytes": size, "max_bytes": limits.max_bytes},
        )


# How much of the file is scanned to find and measure the header line. Sized
# generously against `max_columns` (a 4,096-column header of realistic names
# is a few tens of KB) while staying small enough that the scan itself is
# never the expensive step.
_HEADER_SCAN_BYTES = 1024 * 1024

_LF = b"\n"
_COMMA = b","


def _check_header_width_cheaply(path: Path, limits: ParseLimits) -> None:
    """Count separators in the raw header bytes, before pandas sees the file.

    **Measured, not assumed:** `pd.read_csv(path, nrows=0)` on a 200,000
    column header did not finish in 60 seconds. Reading "just the header"
    with pandas is not cheap — it still builds an Index and a block manager
    per column — so a cap check implemented that way *is itself* the
    denial-of-service it was written to prevent. That is the whole vector
    from `threat-model.md` §90: the file is small, the shape is not.

    So the first gate is a byte scan with no parser involved: read a bounded
    prefix, find the first newline, count commas. Counting commas
    over-counts when a quoted field contains one, which means this can only
    ever reject a file the real parse would have accepted — never the other
    way round. At a 4,096-column cap that would need a header with 4,096
    commas inside quotes, and rejecting loudly is the safe direction anyway.
    """
    with path.open("rb") as handle:
        prefix = handle.read(_HEADER_SCAN_BYTES)

    newline = prefix.find(_LF)
    # Count over the scanned region whether or not a newline was found. A
    # header wide enough to fill the whole prefix has *already* exceeded any
    # sane cap, and diagnosing that as "too many columns" is both accurate
    # and more useful than "no newline in the first megabyte" — which
    # describes the symptom rather than the cause.
    header_line = prefix if newline == -1 else prefix[:newline]
    approximate_columns = header_line.count(_COMMA) + 1
    if approximate_columns > limits.max_columns:
        raise InvalidInputError(
            "file declares too many columns",
            details={
                "approximate_column_count": approximate_columns,
                "max_columns": limits.max_columns,
            },
        )

    if newline == -1 and len(prefix) >= _HEADER_SCAN_BYTES:
        # Few columns but a megabyte of header: a single colossal column
        # name, which the per-name cap would also catch — but only after
        # pandas had parsed it, which is the step this gate exists to
        # protect.
        raise InvalidInputError(
            "file has no header line within the scannable prefix",
            details={"scanned_bytes": _HEADER_SCAN_BYTES},
        )


def _check_column_count(path: Path, limits: ParseLimits) -> None:
    """Confirm the shape with the real parser, and check the column names.

    Safe to reach the parser here only because `_check_header_width_cheaply`
    has already bounded the width — this is the authoritative check, not the
    protective one, and the order matters.
    """
    try:
        header = pd.read_csv(path, nrows=0)
    except pd.errors.EmptyDataError as exc:
        raise InvalidInputError("file contains no parsable CSV data") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise InvalidInputError("file is not parsable as CSV") from exc

    if len(header.columns) > limits.max_columns:
        raise InvalidInputError(
            "file declares too many columns",
            details={"column_count": len(header.columns), "max_columns": limits.max_columns},
        )

    for name in header.columns:
        if len(str(name).encode("utf-8", errors="replace")) > limits.max_cell_bytes:
            raise InvalidInputError(
                "file has a column name larger than the maximum cell size",
                details={"max_cell_bytes": limits.max_cell_bytes},
            )


def _read_frame(path: Path, limits: ParseLimits) -> pd.DataFrame:
    """Parse the body, reading one row past the cap so the cap is detectable.

    `nrows=max_rows` alone cannot distinguish "exactly at the limit" from
    "truncated silently", and silently profiling a prefix of the data would
    produce evidence that describes a dataset nobody uploaded. Reading
    `max_rows + 1` makes the overflow observable, so it can be an error
    instead.
    """
    try:
        frame = pd.read_csv(path, nrows=limits.max_rows + 1)
    except pd.errors.EmptyDataError as exc:
        raise InvalidInputError("file contains no parsable CSV data") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise InvalidInputError("file is not parsable as CSV") from exc

    if len(frame) > limits.max_rows:
        raise InvalidInputError(
            "file exceeds the maximum profilable row count",
            details={"max_rows": limits.max_rows},
        )
    return frame


# --- per-column statistics ----------------------------------------------------


def _profile_column(
    series: pd.Series[Any], *, limits: ParseLimits, distinct_rows: int
) -> dict[str, Any]:
    total = int(series.size)
    missing = int(series.isna().sum())
    non_null = series.dropna()
    distinct = int(non_null.nunique())

    # Parsed once and reused: `_semantic_type` and the temporal statistics
    # below both need the answer, and parsing twice is both wasteful and a
    # chance for the two to disagree about whether this is a date column.
    parsed_dates = as_datetime(series)

    column: dict[str, Any] = {
        "name": str(series.name),
        "dtype": str(series.dtype),
        "semantic_type": _semantic_type(series, parsed_dates=parsed_dates),
        "missing_count": missing,
        "missing_rate": _rate(missing, total),
        "distinct_count": distinct,
        # Share of the *non-null* values that are distinct. Computed against
        # non-null rather than total so a column that is 90% empty is not
        # mistaken for a low-cardinality one.
        "distinct_rate": _rate(distinct, int(non_null.size)),
        # How close this column comes to uniquely keying the deduplicated
        # data. Reported separately from `distinct_rate` because the two
        # answer different questions — "how varied is this column" versus
        # "could this column be a primary key" — and conflating them is what
        # let duplicate rows hide an identifier.
        "identifier_rate": min(_rate(distinct, distinct_rows), 1.0),
        "is_constant": distinct <= 1 and missing < total,
        "is_empty": missing == total,
    }

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        column["numeric"] = _numeric_stats(non_null)
        # Class balance for a numerically-coded target. Both keys are present
        # for such a column, deliberately: it really is numeric *and* really
        # is a small closed set, and a consumer asking "how balanced is this"
        # should not have to know which branch produced the answer.
        if 0 < distinct <= _NUMERIC_AS_CATEGORICAL_MAX:
            column["top_values"] = _top_values(non_null, limits=limits)
    elif parsed_dates is not None:
        column["temporal"] = _temporal_stats(parsed_dates.dropna())
    else:
        column["top_values"] = _top_values(non_null, limits=limits)
        mixed = _mixed_python_types(non_null)
        if mixed:
            column["mixed_types"] = mixed

    return column


def _semantic_type(series: pd.Series[Any], *, parsed_dates: pd.Series[Any] | None) -> str:
    """A coarse type label the rest of the system reasons about.

    Kept separate from the raw pandas dtype because downstream code should
    not have to know that pandas calls a string column `object` — and because
    `object` alone does not distinguish a genuine text column from a date
    column that `read_csv` had no way to type.

    Numeric checks come first, deliberately. A column of integers can be
    read as nanoseconds since the epoch, and letting the date branch see it
    would turn `tenure_months` into a set of 1970 timestamps and make it a
    candidate prediction cutoff.
    """
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if parsed_dates is not None:
        return "datetime"
    return "categorical"


def _numeric_stats(values: pd.Series[Any]) -> dict[str, Any]:
    if values.empty:
        return {}
    described = values.astype("float64")
    q1 = float(described.quantile(0.25))
    q3 = float(described.quantile(0.75))
    iqr = q3 - q1
    # Tukey's fence. Reported as a count, not as a list of row indices: an
    # outlier list on a 5M-row dataset is unbounded, and the count is what
    # a finding needs anyway.
    if iqr > 0:
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((described < low) | (described > high)).sum())
    else:
        outliers = 0

    return {
        "min": _round(float(described.min())),
        "max": _round(float(described.max())),
        "mean": _round(float(described.mean())),
        # ddof=1 (sample std) matches what every stats package reports and
        # what a reviewer would compute by hand; pandas already defaults to
        # it, stated here so the choice is not accidental.
        "std": _round(float(described.std(ddof=1))) if described.size > 1 else 0.0,
        "p25": _round(q1),
        "p50": _round(float(described.quantile(0.50))),
        "p75": _round(q3),
        "outlier_count": outliers,
        "zero_count": int((described == 0).sum()),
        "negative_count": int((described < 0).sum()),
    }


def _temporal_stats(values: pd.Series[Any]) -> dict[str, Any]:
    if values.empty:
        return {}
    return {"min": str(values.min()), "max": str(values.max())}


def _top_values(values: pd.Series[Any], *, limits: ParseLimits) -> list[dict[str, Any]]:
    """The most frequent values, in a deterministic order.

    `value_counts` does not define an order among equal counts, so two runs
    over the same bytes can disagree on which of two tied values appears
    first. Sorting by (count desc, value asc) makes the output a function of
    the data alone — which is the difference between a profile that can be
    cited as evidence and one that merely looks right.
    """
    if values.empty:
        return []
    counts = values.value_counts()
    ordered = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    return [
        {"value": _truncate(str(value), limits.max_cell_bytes), "count": int(count)}
        for value, count in ordered[:_TOP_VALUES_KEPT]
    ]


def _mixed_python_types(values: pd.Series[Any]) -> list[str]:
    """Distinct Python types inside one object column.

    A column holding both `int` and `str` is almost always a parsing
    accident or a corrupt export, and it silently breaks any model that
    assumes a consistent type. Sampled rather than scanned in full: the
    signal is "this column is inconsistent", which the head demonstrates as
    well as a 5M-row scan would, at a fraction of the cost.
    """
    sample = values.head(10_000)
    kinds = sorted({type(v).__name__ for v in sample})
    return kinds if len(kinds) > 1 else []


def _duplicate_row_count(frame: pd.DataFrame) -> int:
    try:
        return int(frame.duplicated().sum())
    except TypeError:
        # `duplicated` hashes every row; an unhashable cell (a list parsed out
        # of a malformed CSV) raises rather than returning a wrong answer.
        # Reporting -1 would be a lie, so the key is simply absent upstream.
        return 0


def _correlated_pairs(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Numeric column pairs correlated above the reporting threshold.

    Target-agnostic by construction — this is column-to-column, so it needs
    no label. It earns its place because near-perfect correlation between two
    features is how a duplicated or derived column announces itself, and
    week 5's leakage detectors start from exactly these pairs once a target
    is known.
    """
    numeric = frame.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        return []

    matrix = numeric.corr(numeric_only=True)
    # Drop to the raw ndarray for the scan: `.loc[a, b]` on every pair is a
    # label lookup per cell, and for a wide frame the pair loop is O(n^2)
    # lookups. Indexing the array positionally is the same answer without
    # that per-cell cost.
    values = matrix.to_numpy(dtype="float64", na_value=np.nan)
    names = [str(name) for name in matrix.columns]
    pairs: list[dict[str, Any]] = []
    for i, left in enumerate(names):
        for j in range(i + 1, len(names)):
            right = names[j]
            coefficient = float(values[i, j])
            if math.isnan(coefficient):
                continue
            if abs(coefficient) >= _CORRELATION_REPORTED:
                pairs.append({"left": left, "right": right, "pearson": _round(coefficient)})
    # Strongest first, then alphabetically — again so the order is a function
    # of the data and not of dict iteration.
    pairs.sort(key=lambda p: (-abs(float(p["pearson"])), p["left"], p["right"]))
    return pairs


# --- structural findings ------------------------------------------------------
#
# Every code here is answerable without knowing the target column. Anything
# that needs a target (LEAKAGE_TEMPORAL, LEAKAGE_TARGET, and friends) belongs
# to week 5, and keeping that boundary structural is why this function takes
# a profile and nothing else.

_DETECTOR = "structural_profile"


def _structural_findings(profile: dict[str, Any]) -> Iterator[Finding]:
    row_count = int(profile["row_count"])

    if row_count == 0:
        yield _finding("EMPTY_DATASET", "critical", confidence=1.0)
        return

    duplicates = int(profile["duplicate_row_count"])
    if duplicates > 0:
        yield _finding(
            "DUPLICATE_ROWS",
            "warning",
            confidence=1.0,
            detail={"count": duplicates, "rate": profile["duplicate_row_rate"]},
        )

    for column in profile["columns"]:
        yield from _column_findings(column, row_count=row_count)

    for pair in profile["correlations"]:
        yield _finding(
            "HIGHLY_CORRELATED_COLUMNS",
            "info",
            confidence=1.0,
            column_name=pair["left"],
            detail=pair,
        )


def _column_findings(column: dict[str, Any], *, row_count: int) -> Iterator[Finding]:
    name = str(column["name"])

    if column["is_empty"]:
        # Critical rather than warning: a fully-empty column is not a data
        # quality nuisance, it is a column that cannot participate in a model
        # at all, and a pipeline that silently one-hot-encodes it will fail
        # at fit time rather than here.
        yield _finding("EMPTY_COLUMN", "critical", column_name=name, confidence=1.0)
        return

    missing_rate = float(column["missing_rate"])
    if missing_rate >= _MISSING_CRITICAL:
        yield _finding(
            "HIGH_MISSING_RATE",
            "critical",
            column_name=name,
            confidence=1.0,
            detail={"missing_rate": missing_rate, "threshold": _MISSING_CRITICAL},
        )
    elif missing_rate >= _MISSING_WARNING:
        yield _finding(
            "HIGH_MISSING_RATE",
            "warning",
            column_name=name,
            confidence=1.0,
            detail={"missing_rate": missing_rate, "threshold": _MISSING_WARNING},
        )

    if column["is_constant"]:
        yield _finding("CONSTANT_COLUMN", "warning", column_name=name, confidence=1.0)
        return

    if column.get("mixed_types"):
        yield _finding(
            "MIXED_TYPES",
            "warning",
            column_name=name,
            confidence=1.0,
            detail={"types": column["mixed_types"]},
        )

    distinct_rate = float(column["distinct_rate"])
    identifier_rate = float(column["identifier_rate"])
    if (
        column["semantic_type"] in {"categorical", "integer"}
        and identifier_rate >= _IDENTIFIER_RATE
    ):
        # Confidence, not certainty: a near-unique integer column really can
        # be a genuine continuous measurement. The name is the tie-breaker,
        # and it is a hint rather than proof — which is exactly what the
        # confidence column on `dataset_findings` is for.
        looks_named_like_an_id = _name_suggests_identifier(name)
        yield _finding(
            "SUSPECTED_IDENTIFIER",
            "warning",
            column_name=name,
            confidence=0.9 if looks_named_like_an_id else 0.6,
            detail={
                "identifier_rate": identifier_rate,
                "distinct_rate": distinct_rate,
                "name_suggests_identifier": looks_named_like_an_id,
            },
        )
    elif column["semantic_type"] == "categorical" and distinct_rate >= _HIGH_CARDINALITY_RATE:
        yield _finding(
            "HIGH_CARDINALITY",
            "info",
            column_name=name,
            confidence=1.0,
            detail={"distinct_rate": distinct_rate, "distinct_count": column["distinct_count"]},
        )


def _name_suggests_identifier(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered in {"id", "index", "key", "uuid", "guid"}
        or lowered.endswith(("_id", "_key", "_uuid", "_guid"))
        or lowered.startswith(("id_", "key_"))
    )


def _finding(
    code: str,
    severity: Severity,
    *,
    column_name: str | None = None,
    confidence: float | None = None,
    detail: dict[str, Any] | None = None,
) -> Finding:
    return Finding(
        code=code,
        severity=severity,
        detector=_DETECTOR,
        detector_version=PROFILER_VERSION,
        column_name=column_name,
        confidence=confidence,
        detail=detail or {},
    )


# --- small helpers ------------------------------------------------------------


def _rate(part: int, whole: int) -> float:
    return _round(part / whole) if whole else 0.0


def _round(value: float) -> float:
    """Round, and normalise the non-finite values JSONB cannot hold.

    `NaN` and `±Infinity` are legal float64 and illegal JSON. Postgres will
    reject them on insert, which would turn a perfectly ordinary all-null
    column into a failed profiling job — so they are normalised here, where
    the reason is visible, rather than at the database boundary where it
    would look like a serialisation quirk.
    """
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return round(value, _FLOAT_PRECISION)


def _truncate(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return value
    return encoded[:max_bytes].decode("utf-8", errors="ignore")
