"""Data checks on synthetic frames: each check fires on its problem and stays quiet without it.

The negatives matter more than the positives. A check that fires on a correctly built
validation (grouped folds, time-ordered folds) would send the audit chasing noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, TimeSeriesSplit

from app.audit.analysis.data_checks import run_data_checks


def _folds(splitter, x, groups=None):
    return [(t, v) for t, v in splitter.split(x, groups=groups)]


def _entity_frame(customers: int = 60, per: int = 8) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(customers), per)
    attrs = rng.normal(size=(customers, 3))[ids]
    x = pd.DataFrame(attrs, columns=["a", "b", "c"])
    x["noise"] = rng.normal(size=len(x))
    return x, pd.Series(rng.integers(0, 2, len(x))), ids


def _kinds(result) -> list[str]:
    return [f.kind for f in result.findings]


def test_entity_overlap_is_found_under_shuffled_kfold_and_not_under_grouped_folds() -> None:
    x, y, ids = _entity_frame()

    shuffled = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))
    grouped = run_data_checks(x, y, _folds(GroupKFold(5), x, ids))

    assert "ENTITY_OVERLAP" in _kinds(shuffled)
    assert "ENTITY_OVERLAP" not in _kinds(grouped)


def test_a_user_confirmed_entity_column_is_used_instead_of_inference() -> None:
    x, y, ids = _entity_frame()
    x["cust"] = ids

    result = run_data_checks(
        x.drop(columns=["a", "b", "c"]),
        y,
        _folds(KFold(5, shuffle=True, random_state=0), x),
        entity_columns=["cust"],
    )

    [finding] = [f for f in result.findings if f.kind == "ENTITY_OVERLAP"]
    assert finding.columns == ["cust"] and finding.detail["inferred"] is False


def test_unique_continuous_columns_are_not_mistaken_for_entities() -> None:
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(400, 5)), columns=list("abcde"))
    y = pd.Series(rng.integers(0, 2, 400))

    result = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))

    assert result.findings == []


def test_time_order_is_flagged_for_shuffled_folds_but_not_for_a_time_series_split() -> None:
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"day": np.arange(500), "s": rng.normal(size=500)})
    y = pd.Series(rng.integers(0, 2, 500))

    shuffled = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))
    ordered = run_data_checks(x, y, _folds(TimeSeriesSplit(5), x))

    assert "TIME_ORDER_IGNORED" in _kinds(shuffled)
    assert "TIME_ORDER_IGNORED" not in _kinds(ordered)


def test_datetime_columns_count_as_time() -> None:
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=300), "s": rng.normal(size=300)})
    y = pd.Series(rng.integers(0, 2, 300))

    result = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))

    assert "TIME_ORDER_IGNORED" in _kinds(result)


def test_exact_row_copies_across_the_split_are_reported_with_their_share() -> None:
    rng = np.random.default_rng(4)
    base = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    x = pd.concat([base, base.iloc[:40]], ignore_index=True)
    y = pd.Series(rng.integers(0, 2, len(x)))

    result = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))

    [finding] = [f for f in result.findings if f.kind == "CROSS_SPLIT_DUPLICATES"]
    assert finding.measure > 0.1 and finding.intervention == "DEDUPLICATE_THEN_SPLIT"


def test_a_column_that_restates_the_outcome_is_flagged_but_a_merely_strong_one_is_not() -> None:
    rng = np.random.default_rng(5)
    y = pd.Series(rng.integers(0, 2, 600))
    x = pd.DataFrame(rng.normal(size=(600, 4)), columns=list("abcd"))
    strong = x.assign(a=y * 1.0 + rng.normal(scale=1.5, size=600))
    proxy = x.assign(post=y * 5.0 + rng.normal(scale=0.2, size=600))
    folds = _folds(KFold(5, shuffle=True, random_state=0), x)

    assert "TARGET_PROXY_COLUMN" not in _kinds(run_data_checks(strong, y, folds))
    [finding] = [
        f for f in run_data_checks(proxy, y, folds).findings if f.kind == "TARGET_PROXY_COLUMN"
    ]
    assert finding.columns == ["post"] and finding.intervention == "DROP_COLUMN"


def test_rows_that_match_only_because_the_columns_cannot_tell_them_apart_are_not_copies() -> None:
    """ADR-032: one 7-level feature over 2000 customers. Every row "matches" another by chance,
    so dropping the matches left a handful of rows and reported a 0.48 drop that meant nothing."""
    rng = np.random.default_rng(5)
    x = pd.DataFrame({"education": rng.integers(0, 7, 2000)})
    y = pd.Series(rng.integers(0, 2, len(x)))

    result = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))

    assert "CROSS_SPLIT_DUPLICATES" not in _kinds(result)


def test_copies_are_still_found_when_low_cardinality_columns_sit_beside_a_continuous_one() -> None:
    """heart.csv: 302 patients repeated to 1025 rows, mostly categorical columns plus vitals."""
    rng = np.random.default_rng(6)
    base = pd.DataFrame({"sex": rng.integers(0, 2, 300), "cp": rng.integers(0, 4, 300),
                         "chol": rng.normal(240, 40, 300)})  # fmt: skip
    x = pd.concat([base] * 3, ignore_index=True)
    y = pd.Series(rng.integers(0, 2, len(x)))

    result = run_data_checks(x, y, _folds(KFold(5, shuffle=True, random_state=0), x))

    assert "CROSS_SPLIT_DUPLICATES" in _kinds(result)
