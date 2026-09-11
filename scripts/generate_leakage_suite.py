"""A labelled evaluation suite for the leakage detectors.

`00 scope and plan.md` §3.4, which is the whole argument for this file:

> Leakage detection is a **classifier with precision and recall**. Build it
> without a labelled suite and every subsequent change is a guess. Twelve
> synthetic datasets with known planted defects is a day of work and it
> converts the entire rest of the project from vibes into measurement —
> which is, note, the exact thesis of the product you are building.

Week 4 demonstrated the point a week early and at the profiler's expense: an
answer-key test caught a false negative (duplicate rows masking an identifier)
that no amount of code review would have.

**Half of these datasets are clean on purpose.** A suite containing only
leaky datasets measures recall and nothing else, and a detector that returns
"leakage" for every input would score a perfect 100%. The negative cases are
what make precision meaningful, and precision is what stops the product
crying wolf until users ignore it.

Every dataset is generated from a fixed seed and carries explicit ground
truth: the set of `(code, column)` pairs a correct detector must report.
Anything a detector reports that is not in that set is a false positive.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 20260912
N_ROWS = 2_000

OUTPUT_DIR = Path("data/generated/leakage_suite")


@dataclass(frozen=True)
class LabelledDataset:
    """One test case: a frame, a problem spec, and the expected findings."""

    name: str
    frame: pd.DataFrame
    target: str
    time_column: str | None
    task_type: str
    # The (code, column) pairs a correct detector must report. Empty for the
    # clean datasets, which is what makes them a precision test.
    expected: set[tuple[str, str]] = field(default_factory=set)
    notes: str = ""


def _base_frame(rng: np.random.Generator, n: int = N_ROWS) -> pd.DataFrame:
    """A legitimate, non-leaky dataset with genuine signal.

    Genuine signal matters: a detector tested only against noise would never
    face the hard case, which is a strong-but-honest feature it must *not*
    flag. `tenure` and `support_tickets` really do drive the target here.
    """
    tenure = rng.integers(1, 72, size=n)
    charges = np.round(rng.uniform(20, 150, size=n), 2)
    tickets = rng.poisson(1.5, size=n)
    contract = rng.choice(["monthly", "yearly", "two_year"], size=n, p=[0.6, 0.3, 0.1])

    logit = (
        -1.2
        - 0.03 * tenure
        + 0.35 * tickets
        + 0.010 * charges
        + np.where(contract == "monthly", 0.8, 0.0)
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = (rng.uniform(size=n) < probability).astype(int)

    return pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "tenure_months": tenure,
            "monthly_charges": charges,
            "support_tickets": tickets,
            "contract_type": contract,
            "churn": churn,
        }
    )


def _dates_for(rng: np.random.Generator, frame: pd.DataFrame) -> pd.Series:
    """A signup date per row, spread over two years."""
    offsets = rng.integers(0, 730, size=len(frame))
    return pd.to_datetime("2023-01-01") + pd.to_timedelta(offsets, unit="D")


def build_suite() -> list[LabelledDataset]:
    """Thirteen datasets: seven leaky, six clean."""
    rng = np.random.default_rng(SEED)
    suite: list[LabelledDataset] = []

    # --- 1. direct target leakage: the target re-encoded -----------------------
    frame = _base_frame(rng)
    frame["churn_status"] = np.where(frame["churn"] == 1, "CHURNED", "ACTIVE")
    suite.append(
        LabelledDataset(
            name="target_duplicate_exact",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            expected={("LEAKAGE_TARGET_DUPLICATE", "churn_status")},
            notes="CONTEXT.md §27's first example, verbatim.",
        )
    )

    # --- 2. target leakage with label noise ----------------------------------
    frame = _base_frame(rng)
    noisy = frame["churn"].to_numpy().copy()
    flip = rng.uniform(size=len(frame)) < 0.03
    noisy[flip] = 1 - noisy[flip]
    frame["retention_flag"] = np.where(noisy == 1, "LOST", "KEPT")
    suite.append(
        LabelledDataset(
            name="target_duplicate_noisy",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            expected={("LEAKAGE_TARGET_DUPLICATE", "retention_flag")},
            notes="3% label noise — a re-encoding is rarely perfect in the wild.",
        )
    )

    # --- 3. temporal leakage: the flagship case ------------------------------
    frame = _base_frame(rng)
    signup = _dates_for(rng, frame)
    frame["signup_date"] = signup
    churn_date = signup + pd.to_timedelta(rng.integers(30, 400, size=len(frame)), unit="D")
    frame["churn_date"] = churn_date.where(frame["churn"] == 1)
    # For churned rows, last activity is recorded AFTER the churn event —
    # information that could not exist at prediction time.
    after = churn_date + pd.to_timedelta(rng.integers(5, 45, size=len(frame)), unit="D")
    before = signup + pd.to_timedelta(rng.integers(1, 25, size=len(frame)), unit="D")
    frame["last_activity_date"] = np.where(frame["churn"] == 1, after, before)
    frame["last_activity_date"] = pd.to_datetime(frame["last_activity_date"])
    suite.append(
        LabelledDataset(
            name="temporal_after_cutoff",
            frame=frame,
            target="churn",
            time_column="churn_date",
            task_type="binary_classification",
            expected={("LEAKAGE_TEMPORAL", "last_activity_date")},
            notes="The week-0 planted defect, and data-model.md §3.2's named code.",
        )
    )

    # --- 4. temporal leakage in only a minority of rows ----------------------
    frame = _base_frame(rng)
    signup = _dates_for(rng, frame)
    frame["signup_date"] = signup
    cutoff = signup + pd.to_timedelta(rng.integers(60, 300, size=len(frame)), unit="D")
    frame["decision_date"] = cutoff
    shifted = rng.integers(-200, 10, size=len(frame))
    # Only ~8% of rows violate. A detector that only fires on a majority
    # violation would miss real, partial leakage.
    violating = rng.uniform(size=len(frame)) < 0.08
    shifted[violating] = rng.integers(5, 60, size=int(violating.sum()))
    frame["survey_date"] = cutoff + pd.to_timedelta(shifted, unit="D")
    suite.append(
        LabelledDataset(
            name="temporal_partial_violation",
            frame=frame,
            target="churn",
            time_column="decision_date",
            task_type="binary_classification",
            expected={("LEAKAGE_TEMPORAL", "survey_date")},
            notes="Only ~8% of rows are after the cutoff.",
        )
    )

    # --- 5. identifier leakage -----------------------------------------------
    frame = _base_frame(rng)
    # The earliest 20% of IDs are an acquisition cohort that churns far more,
    # so the key predicts the target with no causal link whatsoever.
    early = frame["customer_id"] <= int(0.2 * len(frame))
    boosted = frame["churn"].to_numpy().copy()
    boosted[early.to_numpy() & (rng.uniform(size=len(frame)) < 0.6)] = 1
    frame["churn"] = boosted
    suite.append(
        LabelledDataset(
            name="identifier_cohort",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            expected={("LEAKAGE_IDENTIFIER", "customer_id")},
            notes="CONTEXT.md §27: an identifier indirectly encoding the target.",
        )
    )

    # --- 6. a WEAK identifier cohort: the detection boundary ------------------
    # Deliberately much weaker than case 5, and sized to match the week-0
    # churn dataset, where the planted cohort lifts churn from ~21% to ~28%.
    # That real dataset was missed by the first version of this detector, and
    # the suite could not tell — every identifier case in it was either far
    # above the threshold or far below. A suite with no case near the boundary
    # cannot choose a boundary, so this one exists to make the threshold
    # answerable by measurement rather than by taste.
    #
    # Sized by measurement: at 5,000 rows with this lift the identifier scores
    # 3.0x its noise floor, which is where the real week-0 dataset sits (2.97x).
    # The innocent identifiers elsewhere in this suite score 0.41x-1.96x, so
    # the two populations are genuinely separated and a threshold between them
    # is a choice backed by evidence rather than by preference.
    frame = _base_frame(rng, n=5000)
    early = frame["customer_id"] <= int(0.2 * len(frame))
    boosted = frame["churn"].to_numpy().copy()
    lift = early.to_numpy() & (rng.uniform(size=len(frame)) < 0.20)
    boosted[lift] = 1
    frame["churn"] = boosted
    suite.append(
        LabelledDataset(
            name="identifier_cohort_weak",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            expected={("LEAKAGE_IDENTIFIER", "customer_id")},
            notes="The detection boundary: a cohort effect of only a few points.",
        )
    )

    # --- 7. a strong but non-duplicating leaky feature ------------------------
    frame = _base_frame(rng)
    # A field populated by the same process that produced the label: it is
    # informative but does not restate the target, so it belongs to
    # HIGH_ASSOCIATION rather than TARGET_DUPLICATE.
    noise = rng.uniform(size=len(frame))
    frame["exit_survey_score"] = np.where(
        frame["churn"] == 1,
        rng.integers(1, 4, size=len(frame)),
        rng.integers(3, 11, size=len(frame)),
    )
    frame.loc[noise < 0.25, "exit_survey_score"] = rng.integers(
        1, 11, size=int((noise < 0.25).sum())
    )
    suite.append(
        LabelledDataset(
            name="high_association_feature",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            expected={("LEAKAGE_HIGH_ASSOCIATION", "exit_survey_score")},
            notes="Predictive because of how it was collected, not a re-encoding.",
        )
    )

    # --- 8-13. the clean half: every one of these must report nothing --------

    frame = _base_frame(rng)
    suite.append(
        LabelledDataset(
            name="clean_baseline",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            notes="Genuine signal, no leakage. The basic precision case.",
        )
    )

    frame = _base_frame(rng)
    signup = _dates_for(rng, frame)
    frame["signup_date"] = signup
    frame["decision_date"] = signup + pd.to_timedelta(
        rng.integers(90, 400, size=len(frame)), unit="D"
    )
    # Every other date is strictly BEFORE the cutoff — the case a naive
    # "two date columns is suspicious" rule would flag and must not.
    frame["first_contact_date"] = signup + pd.to_timedelta(
        rng.integers(1, 30, size=len(frame)), unit="D"
    )
    suite.append(
        LabelledDataset(
            name="clean_dates_before_cutoff",
            frame=frame,
            target="churn",
            time_column="decision_date",
            task_type="binary_classification",
            notes="Multiple date columns, all legitimately before the cutoff.",
        )
    )

    frame = _base_frame(rng)
    # A genuinely strong legitimate feature. The hardest negative case: it is
    # predictive for a real reason, and flagging it would train users to
    # ignore the tool.
    frame["tenure_months"] = np.where(
        frame["churn"] == 1,
        rng.integers(1, 30, size=len(frame)),
        rng.integers(10, 72, size=len(frame)),
    )
    suite.append(
        LabelledDataset(
            name="clean_strong_legitimate_feature",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            notes="Strong but honest signal. Must not be flagged.",
        )
    )

    frame = _base_frame(rng)
    frame["notes_text"] = [f"customer note {i}" for i in range(len(frame))]
    suite.append(
        LabelledDataset(
            name="clean_high_cardinality_text",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            notes="A unique-per-row text column that carries no target signal.",
        )
    )

    frame = _base_frame(rng)
    frame["monthly_charges"] = frame["monthly_charges"].mask(rng.uniform(size=len(frame)) < 0.3)
    frame["contract_type"] = frame["contract_type"].mask(rng.uniform(size=len(frame)) < 0.15)
    suite.append(
        LabelledDataset(
            name="clean_with_missing_values",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            notes="Messy but not leaky — missingness must not read as leakage.",
        )
    )

    frame = _base_frame(rng)
    frame = pd.concat([frame, frame.head(200)], ignore_index=True)
    suite.append(
        LabelledDataset(
            name="clean_with_duplicate_rows",
            frame=frame,
            target="churn",
            time_column=None,
            task_type="binary_classification",
            notes="Duplicate rows are a week-4 structural finding, not leakage.",
        )
    )

    return suite


def main() -> None:
    """Write the suite to disk for inspection.

    The tests build the suite in memory rather than reading these files —
    generation is deterministic, so an on-disk copy is a convenience for
    looking at a case by hand, never the source of truth.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []

    for dataset in build_suite():
        path = OUTPUT_DIR / f"{dataset.name}.csv"
        dataset.frame.to_csv(path, index=False)
        manifest.append(
            {
                "name": dataset.name,
                "rows": len(dataset.frame),
                "target": dataset.target,
                "time_column": dataset.time_column,
                "task_type": dataset.task_type,
                "expected_findings": sorted(list(pair) for pair in dataset.expected),
                "notes": dataset.notes,
            }
        )

    (OUTPUT_DIR / "manifest.json").write_text(
        json.dumps(
            {"seed": SEED, "generated_at": datetime.now().isoformat(), "datasets": manifest},
            indent=2,
        )
    )
    leaky = sum(1 for entry in manifest if entry["expected_findings"])
    clean = len(manifest) - leaky
    print(f"wrote {len(manifest)} datasets to {OUTPUT_DIR} ({leaky} leaky, {clean} clean)")


if __name__ == "__main__":
    main()
