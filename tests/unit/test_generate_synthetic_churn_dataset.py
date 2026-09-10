"""Verifies every issue scripts/generate_synthetic_churn_dataset.py claims to
plant is actually present in its output — a planted-leakage fixture that
silently drifts out of sync with its own ground truth would be worse than
having no fixture at all, since the eventual Phase 6 detector tests trust it
as an answer key.

Loaded via importlib rather than a package import: scripts/ is dev tooling,
deliberately outside the installed `app` package (src-layout), so it has no
`__init__.py` and no entry on sys.path.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).parents[2] / "scripts" / "generate_synthetic_churn_dataset.py"
_spec = importlib.util.spec_from_file_location("generate_synthetic_churn_dataset", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
generate_synthetic_churn_dataset = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = generate_synthetic_churn_dataset
_spec.loader.exec_module(generate_synthetic_churn_dataset)

generate_churn_dataset = generate_synthetic_churn_dataset.generate_churn_dataset


@pytest.fixture(scope="module")
def dataset():
    return generate_churn_dataset(n_rows=5000, seed=42)


def test_deterministic_for_a_given_seed():
    df_a, _ = generate_churn_dataset(n_rows=500, seed=7)
    df_b, _ = generate_churn_dataset(n_rows=500, seed=7)
    pd = importlib.import_module("pandas")
    pd.testing.assert_frame_equal(df_a, df_b)


def test_target_is_imbalanced(dataset):
    df, _ = dataset
    churn_rate = df["churn"].mean()
    assert 0.10 < churn_rate < 0.30


def test_temporal_leak_last_activity_after_churn_date(dataset):
    df, gt = dataset
    churned = df[df["churn"] == 1]
    assert (churned["last_activity_date"] > churned["churn_date"]).all()
    assert gt["planted_issues"]["LEAKAGE_TEMPORAL"]["column"] == "last_activity_date"


def test_direct_target_leakage_column_mostly_agrees_with_target(dataset):
    df, gt = dataset
    agreement = (df["churn_status"] == "churned") == (df["churn"] == 1)
    noise_rate = gt["planted_issues"]["direct_target_leakage"]["label_noise_rate"]
    assert agreement.mean() == pytest.approx(1 - noise_rate, abs=0.02)


def test_identifier_column_carries_a_target_correlated_signal(dataset):
    df, gt = dataset
    cutoff = (
        df["customer_id"].max() * gt["planted_issues"]["identifier_leakage"]["affected_fraction"]
    )
    early_rate = df.loc[df["customer_id"] <= cutoff, "churn"].mean()
    late_rate = df.loc[df["customer_id"] > cutoff, "churn"].mean()
    assert early_rate > late_rate


def test_missing_values_planted_at_the_documented_rate(dataset):
    df, gt = dataset
    col = gt["planted_issues"]["missing_values"]["column"]
    expected_rate = gt["planted_issues"]["missing_values"]["rate"]
    assert df[col].isna().mean() == pytest.approx(expected_rate, abs=0.02)


def test_duplicate_rows_planted_at_the_documented_count(dataset):
    df, gt = dataset
    expected_count = gt["planted_issues"]["duplicate_rows"]["count"]
    assert df.duplicated().sum() == expected_count
