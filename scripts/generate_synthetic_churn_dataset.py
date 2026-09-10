"""Synthetic customer-churn dataset with planted, known leakage.

This is the canonical worked example from CONTEXT.md §4 and §27
(customer_churn.csv, churn_date + last_activity_date) turned into an actual
CSV. It exists so the leakage detectors (Phase 6) have a fixture with a known
answer key to be measured against, and so the golden-path acceptance test has
something concrete to upload.

Every planted issue is deterministic (fixed seed) and recorded in the
returned ground-truth dict — never inferred after the fact by eyeballing the
CSV. `LEAKAGE_TEMPORAL` is the one finding code data-model.md §3.2 names
explicitly; the other planted-issue keys below are this script's own
descriptive labels, not yet-decided detector codes — Phase 6 may name them
differently once the detectors exist.

Run directly to write the CSV + ground truth JSON to data/generated/ (both
gitignored — regenerate, don't commit):

    uv run python scripts/generate_synthetic_churn_dataset.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 5000
EXTRACTION_DATE = pd.Timestamp("2026-01-01")


def generate_churn_dataset(
    n_rows: int = N_ROWS, seed: int = SEED
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return (dataframe, ground_truth). Deterministic for a given seed."""
    rng = np.random.default_rng(seed)

    customer_id = np.arange(1, n_rows + 1)
    tenure_months = rng.integers(1, 72, size=n_rows)
    monthly_charges = np.round(rng.uniform(20, 150, size=n_rows), 2)
    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"], size=n_rows, p=[0.6, 0.25, 0.15]
    )
    num_support_tickets = rng.poisson(1.5, size=n_rows)
    signup_date = pd.Series(
        pd.Timestamp("2023-01-01")
        + pd.to_timedelta(rng.integers(0, 365 * 3, size=n_rows), unit="D")
    )

    # --- real, legitimate churn signal -----------------------------------
    # tenure and contract length reduce churn; charges, support tickets and
    # month-to-month contracts raise it. This is what a model is *supposed*
    # to be able to learn from.
    churn_score = (
        -0.05 * tenure_months
        + 0.02 * monthly_charges
        + 0.6 * (contract_type == "month-to-month")
        + 0.4 * num_support_tickets
        + rng.normal(0, 1.5, size=n_rows)
    )

    # --- planted issue: identifier leakage --------------------------------
    # customer_id is assigned in signup order and carries no real signal by
    # construction, but the first 20% of IDs (an early, poorly-onboarded
    # acquisition cohort) were churned at an elevated rate. A leakage
    # detector should flag customer_id for anomalous target association even
    # though it is "just an identifier."
    early_cohort = customer_id <= int(n_rows * 0.2)
    churn_score = churn_score + 0.9 * early_cohort

    # Standardize, then shift the bias so the base rate lands around ~18%
    # churn (CONTEXT.md §4's "Highly imbalanced target" warning) instead of
    # the 50/50 split a mean-centered logistic would produce.
    churn_z = (churn_score - churn_score.mean()) / churn_score.std()
    churn_prob = 1 / (1 + np.exp(-(churn_z - 1.5)))
    churn = (rng.uniform(size=n_rows) < churn_prob).astype(int)

    # --- planted issue: direct target leakage -----------------------------
    # churn_status restates the target under a different name/encoding, with
    # a little label noise so it isn't a byte-identical duplicate column.
    label_noise = rng.uniform(size=n_rows) < 0.03
    churn_status_bit = np.where(label_noise, 1 - churn, churn)
    churn_status = np.where(churn_status_bit == 1, "churned", "active")

    # --- planted issue: temporal leakage -----------------------------------
    # Churned customers get a churn_date after signup. last_activity_date
    # should only ever reflect activity knowable *before* the prediction
    # point — but here, for churned customers, it is drawn *after*
    # churn_date (e.g. a support callback or reactivation attempt logged
    # post-cancellation). That is future information relative to churn_date
    # leaking into a feature: exactly the CONTEXT.md §4 scenario.
    max_activity_day = (EXTRACTION_DATE - signup_date).dt.days.clip(lower=1)
    churn_day_offset = rng.integers(30, np.maximum(max_activity_day - 10, 31))
    churn_date = pd.Series(pd.NaT, index=range(n_rows), dtype="datetime64[ns]")
    churn_date[churn == 1] = signup_date[churn == 1] + pd.to_timedelta(
        churn_day_offset[churn == 1], unit="D"
    )

    last_activity_date = pd.Series(pd.NaT, index=range(n_rows), dtype="datetime64[ns]")
    non_churned = churn == 0
    last_activity_date[non_churned] = signup_date[non_churned] + pd.to_timedelta(
        rng.integers(0, np.maximum(max_activity_day[non_churned], 1)), unit="D"
    )
    churned = churn == 1
    leak_gap_days = rng.integers(5, 45, size=int(churned.sum()))
    last_activity_date[churned] = churn_date[churned] + pd.to_timedelta(leak_gap_days, unit="D")

    df = pd.DataFrame(
        {
            "customer_id": customer_id,
            "signup_date": signup_date,
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "contract_type": contract_type,
            "num_support_tickets": num_support_tickets,
            "churn_status": churn_status,
            "churn_date": churn_date,
            "last_activity_date": last_activity_date,
            "churn": churn,
        }
    )

    # --- planted issue: missing values -------------------------------------
    # ~12% missing in monthly_charges (CONTEXT.md §4 example warning).
    missing_mask = rng.uniform(size=n_rows) < 0.12
    df.loc[missing_mask, "monthly_charges"] = np.nan

    # --- planted issue: duplicate rows --------------------------------------
    # ~4% of rows are exact duplicates of an earlier row (CONTEXT.md §4
    # example warning) — simulates a duplicate-ingestion bug, not a
    # train/test split artifact.
    n_duplicates = int(n_rows * 0.04)
    duplicate_source_idx = rng.choice(n_rows, size=n_duplicates, replace=False)
    df = pd.concat([df, df.iloc[duplicate_source_idx]], ignore_index=True)

    ground_truth: dict[str, Any] = {
        "seed": seed,
        "n_rows_before_duplication": n_rows,
        "target_column": "churn",
        "planted_issues": {
            "LEAKAGE_TEMPORAL": {
                "column": "last_activity_date",
                "mechanism": (
                    "for churned rows, last_activity_date is drawn 5-45 days "
                    "after churn_date — information unavailable at the "
                    "prediction point"
                ),
                "related_columns": ["churn_date"],
            },
            "direct_target_leakage": {
                "column": "churn_status",
                "mechanism": "restates churn under a different encoding, ~3% label noise",
                "label_noise_rate": 0.03,
            },
            "identifier_leakage": {
                "column": "customer_id",
                "mechanism": (
                    "customer_id <= 20th percentile carries an elevated churn "
                    "rate unrelated to any real feature"
                ),
                "affected_fraction": 0.2,
            },
            "missing_values": {
                "column": "monthly_charges",
                "rate": 0.12,
            },
            "duplicate_rows": {
                "count": n_duplicates,
                "rate": round(n_duplicates / n_rows, 4),
            },
        },
    }
    return df, ground_truth


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-rows", type=int, default=N_ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/generated"), help="output directory"
    )
    args = parser.parse_args()

    df, ground_truth = generate_churn_dataset(n_rows=args.n_rows, seed=args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "customer_churn.csv"
    gt_path = args.out_dir / "customer_churn.ground_truth.json"
    df.to_csv(csv_path, index=False)
    gt_path.write_text(json.dumps(ground_truth, indent=2))
    print(f"wrote {len(df)} rows -> {csv_path}")
    print(f"wrote ground truth -> {gt_path}")


if __name__ == "__main__":
    main()
