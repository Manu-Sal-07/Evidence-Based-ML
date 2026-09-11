"""Unit tests for the deterministic profiler.

Two kinds of test here, and the split is deliberate.

The first kind asserts *specific numbers* on tiny hand-built frames, where the
right answer is obvious by inspection. That is what makes a regression
visible: "the profile still has 12 keys" would pass forever while quietly
computing nonsense.

The second kind runs the real synthetic churn dataset from week 0 — the one
generated with five planted, known defects — and asserts the profiler finds
the structural ones. That dataset exists precisely so detection can be
measured against an answer key rather than eyeballed, and week 5 extends the
same idea into a precision/recall harness.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.domain.errors import InvalidInputError
from app.ml.profiling import (
    _IDENTIFIER_RATE,
    PROFILER_VERSION,
    Finding,
    ParseLimits,
    profile_csv,
    profile_frame,
)


def _codes(findings: list[Finding]) -> set[str]:
    return {f.code for f in findings}


def _column(profile: dict, name: str) -> dict:
    return next(c for c in profile["columns"] if c["name"] == name)


def _finding(findings: list[Finding], code: str, column: str | None = None) -> Finding:
    return next(
        f for f in findings if f.code == code and (column is None or f.column_name == column)
    )


# --- shape and basic statistics -----------------------------------------------


def test_reports_shape_and_per_column_missing_rates() -> None:
    frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [1.0, None, None, 4.0]})

    result = profile_frame(frame)

    assert result.profile["row_count"] == 4
    assert result.profile["column_count"] == 2
    assert _column(result.profile, "a")["missing_count"] == 0
    assert _column(result.profile, "b")["missing_count"] == 2
    assert _column(result.profile, "b")["missing_rate"] == 0.5


def test_numeric_statistics_are_the_values_a_reviewer_would_compute() -> None:
    frame = pd.DataFrame({"x": [1, 2, 3, 4, 100]})

    column = _column(profile_frame(frame).profile, "x")
    stats = column["numeric"]

    assert stats["min"] == 1.0
    assert stats["max"] == 100.0
    assert stats["mean"] == 22.0
    assert stats["p50"] == 3.0
    # 100 sits far outside Tukey's fence on this distribution; the point of
    # asserting the count rather than a boolean is that a change in the fence
    # rule shows up as a number, not as a silent pass.
    assert stats["outlier_count"] == 1


def test_distinct_rate_is_computed_against_non_null_values() -> None:
    """A mostly-empty column must not read as low cardinality.

    Dividing distinct by *total* rows would make a column of 2 distinct
    values in 2 non-null rows out of 100 look like a 2% distinct rate — i.e.
    a nice categorical — when in fact every value present is unique.
    """
    frame = pd.DataFrame({"sparse": ["a", "b"] + [None] * 98})

    column = _column(profile_frame(frame).profile, "sparse")

    assert column["missing_rate"] == 0.98
    assert column["distinct_rate"] == 1.0


def test_semantic_type_distinguishes_bool_from_integer() -> None:
    frame = pd.DataFrame({"flag": [True, False, True], "count": [1, 2, 3]})

    profile = profile_frame(frame).profile

    assert _column(profile, "flag")["semantic_type"] == "boolean"
    assert _column(profile, "count")["semantic_type"] == "integer"
    # A bool column must not acquire numeric stats: mean-of-a-flag is a
    # number that means nothing and invites a downstream misreading.
    assert "numeric" not in _column(profile, "flag")


# --- determinism --------------------------------------------------------------


def test_profiling_the_same_frame_twice_gives_an_identical_profile() -> None:
    """Reproducibility is the property that makes a profile citable.

    Evidence that changes between runs over identical bytes is not evidence.
    """
    frame = pd.DataFrame(
        {"cat": ["a", "b", "a", "c", "b", "a"], "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    )

    assert profile_frame(frame).profile == profile_frame(frame).profile


def test_top_values_break_ties_deterministically() -> None:
    """`value_counts` gives no order among equal counts.

    Two values tied at 2 occurrences must always come back in the same order,
    or two runs over identical bytes disagree.
    """
    frame = pd.DataFrame({"c": ["b", "b", "a", "a", "z"]})

    top = _column(profile_frame(frame).profile, "c")["top_values"]

    assert [entry["value"] for entry in top] == ["a", "b", "z"]
    assert [entry["count"] for entry in top] == [2, 2, 1]


def test_non_finite_floats_are_normalised_for_jsonb() -> None:
    """NaN and Infinity are legal float64 and illegal JSON.

    Postgres rejects them, so an all-null numeric column would otherwise turn
    into a failed profiling job rather than a profile saying "all null".
    """
    frame = pd.DataFrame({"empty_numeric": [np.nan, np.nan, np.nan]})

    profile = profile_frame(frame).profile
    serialised = json.dumps(profile)  # must not raise

    assert "NaN" not in serialised
    assert "Infinity" not in serialised


# --- structural findings ------------------------------------------------------


def test_constant_column_is_flagged() -> None:
    frame = pd.DataFrame({"same": [7, 7, 7, 7], "varies": [1, 2, 3, 4]})

    findings = profile_frame(frame).findings

    assert _finding(findings, "CONSTANT_COLUMN").column_name == "same"
    assert _column(profile_frame(frame).profile, "same")["is_constant"] is True


def test_empty_column_is_critical_not_merely_constant() -> None:
    frame = pd.DataFrame({"nothing": [None, None, None], "ok": [1, 2, 3]})

    finding = _finding(profile_frame(frame).findings, "EMPTY_COLUMN")

    assert finding.severity == "critical"
    assert finding.column_name == "nothing"


def test_missing_rate_escalates_from_warning_to_critical() -> None:
    warn = pd.DataFrame({"c": [1.0] * 7 + [None] * 3})  # 30%
    crit = pd.DataFrame({"c": [1.0] * 4 + [None] * 6})  # 60%

    assert _finding(profile_frame(warn).findings, "HIGH_MISSING_RATE").severity == "warning"
    assert _finding(profile_frame(crit).findings, "HIGH_MISSING_RATE").severity == "critical"


def test_duplicate_rows_are_counted() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})

    result = profile_frame(frame)

    assert result.profile["duplicate_row_count"] == 1
    assert _finding(result.findings, "DUPLICATE_ROWS").detail["count"] == 1


def test_identifier_confidence_is_higher_when_the_name_also_suggests_one() -> None:
    """Confidence, not certainty — and the name is a hint, not proof.

    A near-unique integer column genuinely can be a continuous measurement,
    so the detector must not claim certainty. Encoding the name hint as a
    confidence rather than as a hard rule is what the `confidence` column on
    `dataset_findings` exists for.
    """
    named = pd.DataFrame({"customer_id": range(100)})
    unnamed = pd.DataFrame({"measurement": range(100)})

    named_confidence = _finding(profile_frame(named).findings, "SUSPECTED_IDENTIFIER").confidence
    plain_confidence = _finding(profile_frame(unnamed).findings, "SUSPECTED_IDENTIFIER").confidence

    assert named_confidence is not None and plain_confidence is not None
    assert named_confidence > plain_confidence


def test_mixed_python_types_in_one_column_are_flagged() -> None:
    frame = pd.DataFrame({"messy": [1, "two", 3, "four"]})

    finding = _finding(profile_frame(frame).findings, "MIXED_TYPES")

    assert finding.column_name == "messy"
    assert set(finding.detail["types"]) == {"int", "str"}


def test_perfectly_correlated_columns_are_reported() -> None:
    frame = pd.DataFrame(
        {"a": [1, 2, 3, 4, 5], "double_a": [2, 4, 6, 8, 10], "noise": [5, 1, 4, 2, 3]}
    )

    result = profile_frame(frame)
    pair = result.profile["correlations"][0]

    assert {pair["left"], pair["right"]} == {"a", "double_a"}
    assert pair["pearson"] == 1.0
    assert "HIGHLY_CORRELATED_COLUMNS" in _codes(result.findings)


def test_findings_carry_the_detector_version() -> None:
    """Week 5 scores detectors per version; a finding that cannot say which
    version produced it is one the evaluation harness cannot use."""
    findings = profile_frame(pd.DataFrame({"same": [1, 1, 1]})).findings

    assert all(f.detector_version == PROFILER_VERSION for f in findings)
    assert all(f.detector == "structural_profile" for f in findings)


def test_profiling_takes_no_target_column_argument() -> None:
    """Target-agnosticism, asserted structurally rather than trusted.

    `hld.md` §4.2 calls conflating profiling with leakage detection a common
    design mistake. This test fails the moment someone adds a `target=`
    parameter, which is the point at which the mistake would be made.
    """
    import inspect

    for function in (profile_frame, profile_csv):
        parameters = set(inspect.signature(function).parameters)
        assert not parameters & {"target", "target_column", "time_column"}


# --- parse caps (threat-model.md §90) -----------------------------------------


def test_too_many_columns_is_rejected_from_the_header_alone(tmp_path) -> None:
    """The rejection must not require parsing the body.

    A file declaring a pathological number of columns costs pandas an
    allocation per column, so a check that runs after the full parse runs
    after the damage.
    """
    path = tmp_path / "wide.csv"
    path.write_text(",".join(f"c{i}" for i in range(50)) + "\n" + ",".join("1" for _ in range(50)))

    with pytest.raises(InvalidInputError, match="too many columns"):
        profile_csv(path, limits=ParseLimits(max_columns=10))


def test_too_many_rows_is_rejected_rather_than_silently_truncated(tmp_path) -> None:
    """Profiling a prefix would describe a dataset nobody uploaded."""
    path = tmp_path / "tall.csv"
    path.write_text("a\n" + "\n".join(str(i) for i in range(20)))

    with pytest.raises(InvalidInputError, match="row count"):
        profile_csv(path, limits=ParseLimits(max_rows=5))


def test_oversized_file_is_rejected_before_parsing(tmp_path) -> None:
    path = tmp_path / "big.csv"
    path.write_text("a\n" + "\n".join(str(i) for i in range(1000)))

    with pytest.raises(InvalidInputError, match="maximum profilable size"):
        profile_csv(path, limits=ParseLimits(max_bytes=10))


def test_enormous_column_name_is_rejected(tmp_path) -> None:
    """Column names reach logs, JSONB documents and (week 6) prompts."""
    path = tmp_path / "longname.csv"
    path.write_text("x" * 5000 + "\n1\n")

    with pytest.raises(InvalidInputError, match="column name"):
        profile_csv(path, limits=ParseLimits(max_cell_bytes=100))


def test_empty_file_is_rejected(tmp_path) -> None:
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")

    with pytest.raises(InvalidInputError, match="empty"):
        profile_csv(path)


def test_unparsable_file_raises_a_domain_error_not_a_pandas_error(tmp_path) -> None:
    """A pandas exception escaping here would become a 500.

    Hostile input must produce a typed domain error the edge maps to a 4xx,
    never a stack trace.
    """
    path = tmp_path / "bad.csv"
    path.write_bytes(b"\xff\xfe\x00\x00garbage")

    with pytest.raises(InvalidInputError):
        profile_csv(path)


def test_long_cell_values_are_truncated_in_top_values() -> None:
    frame = pd.DataFrame({"c": ["x" * 500, "y"]})

    top = _column(profile_frame(frame, limits=ParseLimits(max_cell_bytes=50)).profile, "c")

    assert all(len(entry["value"]) <= 50 for entry in top["top_values"])


# --- against the planted answer key -------------------------------------------


# `scripts/` is not an installed package, so the generator is loaded by path —
# the same approach `test_generate_synthetic_churn_dataset.py` already uses.
# Making scripts/ importable would mean adding it to the path, which is the
# accidental-import problem src-layout exists to prevent.
_GENERATOR_PATH = Path(__file__).parents[2] / "scripts" / "generate_synthetic_churn_dataset.py"
_spec = importlib.util.spec_from_file_location("generate_synthetic_churn_dataset", _GENERATOR_PATH)
assert _spec is not None and _spec.loader is not None
_generator = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _generator
_spec.loader.exec_module(_generator)


@pytest.fixture(scope="module")
def churn_frame() -> pd.DataFrame:
    """The week-0 synthetic dataset, generated on demand.

    Generated rather than read from `data/generated/` so the test does not
    depend on a gitignored artefact existing — the generator is deterministic
    for a fixed seed, which is what makes this an answer key rather than a
    snapshot.
    """
    frame, _ground_truth = _generator.generate_churn_dataset(n_rows=5000, seed=42)
    return frame


def test_finds_the_planted_missing_values_and_duplicates(churn_frame: pd.DataFrame) -> None:
    """The week-0 generator plants ~12% missing in `monthly_charges` and ~4%
    exact duplicate rows. Both are structural — no target needed."""
    result = profile_frame(churn_frame)

    charges = _column(result.profile, "monthly_charges")
    assert 0.08 < charges["missing_rate"] < 0.16
    assert result.profile["duplicate_row_count"] > 0
    assert "DUPLICATE_ROWS" in _codes(result.findings)


def test_finds_the_planted_identifier_column(churn_frame: pd.DataFrame) -> None:
    """`customer_id` is unique per row and named like an id.

    Note what this test does *not* claim: it does not detect the identifier
    *leakage* the generator planted (an early-acquisition cohort churning
    more). That needs the target column, so it is week 5's job — and keeping
    that boundary visible here is the point.
    """
    finding = _finding(profile_frame(churn_frame).findings, "SUSPECTED_IDENTIFIER", "customer_id")

    assert finding.severity == "warning"
    assert finding.confidence == 0.9


def test_profiles_the_real_dataset_end_to_end_from_a_csv(tmp_path, churn_frame) -> None:
    path = tmp_path / "customer_churn.csv"
    churn_frame.to_csv(path, index=False)

    result = profile_csv(path)

    assert result.profile["row_count"] == len(churn_frame)
    assert result.profile["column_count"] == len(churn_frame.columns)
    assert result.profiler_version == PROFILER_VERSION
    # Every finding must be structural: no leakage code may appear from a
    # target-agnostic pass, whatever the dataset contains.
    assert not any(f.code.startswith("LEAKAGE_") for f in result.findings)


def test_duplicate_rows_do_not_mask_an_identifier_column() -> None:
    """Regression: one planted defect was hiding another.

    `customer_id` in the week-0 churn dataset is unique per *distinct* row,
    but ~4% exact duplicate rows drag its raw distinct rate to 0.96 — just
    under the 0.99 identifier threshold, so the detector missed a textbook
    identifier. Measuring against deduplicated rows is the fix; this test is
    the smallest case that reproduces the original miss.
    """
    unique = pd.DataFrame({"customer_id": range(100), "v": range(100)})
    with_dupes = pd.concat([unique, unique.head(10)], ignore_index=True)

    # The raw distinct rate alone would now be ~0.91 and miss the column.
    column = _column(profile_frame(with_dupes).profile, "customer_id")
    assert column["distinct_rate"] < _IDENTIFIER_RATE
    assert column["identifier_rate"] == 1.0

    assert "SUSPECTED_IDENTIFIER" in _codes(profile_frame(with_dupes).findings)
