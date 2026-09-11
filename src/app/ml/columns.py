"""Recognising date columns in a CSV.

`pd.read_csv` does not parse dates unless told which columns hold them, so a
`churn_date` column arrives as `object` — indistinguishable, to the profiler,
from a free-text field. That is not a cosmetic problem: the **prediction
cutoff** in a `ProblemSpec` is a date column, and temporal leakage is defined
entirely by comparing one date against another. With every date typed as
"categorical", the flagship finding of this whole product is undetectable.

So this is shared between the profiler (which reports `semantic_type`) and the
leakage detectors (which need real `datetime64` values to compare). One
implementation, so the two can never disagree about which columns are dates —
a disagreement that would show up as a leakage detector silently skipping a
column the profile says exists.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

# Share of non-null values that must parse as dates before the column is
# called one. Not 1.0: a real export has stray blanks and the occasional
# malformed row, and demanding perfection would reject genuine date columns.
# Not 0.5 either — a loose threshold turns numeric-looking strings and free
# text into dates, and a *wrongly* identified cutoff column produces confident,
# wrong temporal-leakage findings, which is worse than producing none.
_PARSE_RATIO = 0.95

# Below this many non-null values the ratio is not evidence of anything: three
# out of three parsing is not a pattern.
_MIN_VALUES = 10


def as_datetime(values: pd.Series[Any]) -> pd.Series[Any] | None:
    """Return the column parsed as datetimes, or `None` if it is not one.

    Returning the parsed series rather than a boolean is deliberate: every
    caller that wants to know *whether* this is a date column also wants the
    parsed values, and parsing twice is both wasteful and a chance for the
    two parses to disagree.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    # Numeric columns are never treated as dates. Pandas will happily read an
    # integer as nanoseconds since the epoch, which would turn `tenure_months`
    # into a set of timestamps in 1970 and make it a candidate cutoff column.
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return None

    non_null = values.dropna()
    if len(non_null) < _MIN_VALUES:
        return None

    # `format="mixed"` parses each value on its own terms rather than
    # inferring one format from the first element and forcing the rest
    # through it. Slower, but a column where most rows share a format and a
    # few do not is exactly the case the ratio test is meant to judge, and
    # strict single-format parsing would fail the whole column on row two.
    parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
    if parsed.notna().sum() / len(non_null) < _PARSE_RATIO:
        return None

    return pd.to_datetime(values, errors="coerce", format="mixed")


def datetime_columns(frame: pd.DataFrame) -> dict[str, pd.Series[Any]]:
    """Every column in the frame that parses as dates, already parsed."""
    found: dict[str, pd.Series[Any]] = {}
    for name in frame.columns:
        parsed = as_datetime(frame[name])
        if parsed is not None:
            found[str(name)] = parsed
    return found
