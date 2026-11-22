"""The derivation, tested where it is pure.

Every test here is literals in and a dict out — no database, no container, no
model. That is the payoff for putting the arithmetic in `domain/evidence.py`
rather than inside the service: the questions that actually decide whether a
result gets oversold ("is lower better for this metric?", "did we compare the
same folds?") are answerable in three lines each.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from app.domain.entities import DatasetFinding
from app.domain.evidence import (
    EVIDENCE_DERIVER_VERSION,
    ExperimentMetrics,
    FoldMetrics,
    comparison_evidence,
    leakage_evidence,
    performance_evidence,
    profile_evidence,
    summarize,
)


def _experiment(
    *,
    kind: str = "CANDIDATE",
    metric: str = "pr_auc",
    values: list[float] | None = None,
    fold_indexes: list[int | None] | None = None,
    model_key: str = "logistic_regression",
    experiment_id: UUID | None = None,
    validation_spec: dict[str, object] | None = None,
) -> ExperimentMetrics:
    values = [0.8, 0.82, 0.84] if values is None else values
    indexes = list(range(len(values))) if fold_indexes is None else fold_indexes
    return ExperimentMetrics(
        experiment_id=experiment_id or uuid4(),
        plan_version_id=uuid4(),
        kind=kind,  # type: ignore[arg-type]
        model_key=model_key,
        primary_metric=metric,
        executor_version="1.0.0",
        sandbox_image="sandbox:pinned",
        validation_spec=(
            {
                "strategy": "stratified_kfold",
                "n_splits": len(values),
                "shuffle": True,
                "random_seed": 42,
            }
            if validation_spec is None
            else validation_spec
        ),
        folds=[
            FoldMetrics(fold_index=index, metrics={metric: value})
            for index, value in zip(indexes, values, strict=True)
        ],
    )


# --- aggregation --------------------------------------------------------------


def test_summarize_reports_the_spread_beside_the_mean() -> None:
    summary = summarize("pr_auc", [0.80, 0.84, 0.88])

    assert summary.mean == pytest.approx(0.84)
    assert summary.minimum == 0.80
    assert summary.maximum == 0.88
    assert summary.n_folds == 3
    # Sample standard deviation (n-1), not population: five folds are a sample
    # of how the training procedure behaves, not the population of it.
    assert summary.stdev == pytest.approx(0.04)


def test_a_single_fold_has_no_measured_spread() -> None:
    """`statistics.stdev` raises on one value; reporting 0.0 is the honest answer.

    It is honest only because `n_folds` is stored next to it — a reader who
    sees `stdev: 0.0, n_folds: 1` knows the spread was never measured, which
    is a different fact from five folds that all agreed.
    """
    summary = summarize("pr_auc", [0.9])

    assert summary.stdev == 0.0
    assert summary.n_folds == 1


def test_summarize_refuses_to_invent_a_number_from_nothing() -> None:
    with pytest.raises(ValueError, match="no measured folds"):
        summarize("pr_auc", [])


# --- performance --------------------------------------------------------------


def test_performance_evidence_carries_its_provenance() -> None:
    experiment = _experiment()

    evidence = performance_evidence(experiment)

    assert evidence is not None
    assert evidence.kind == "MODEL_PERFORMANCE"
    assert evidence.derivation_key == f"MODEL_PERFORMANCE:{experiment.experiment_id}"
    assert evidence.tool_version == EVIDENCE_DERIVER_VERSION
    # §32: the numbers came from the executor inside a pinned image, and the
    # row has to be able to say so. Without these a rerun that disagrees has
    # no explanation.
    assert evidence.parameters["executor_version"] == "1.0.0"
    assert evidence.parameters["sandbox_image"] == "sandbox:pinned"
    assert evidence.payload["metrics"]["pr_auc"]["n_folds"] == 3


def test_an_experiment_that_measured_nothing_produces_no_evidence() -> None:
    """A failed container is a recorded experiment, not a recorded score.

    Week 9 keeps the `experiments` row when the container is OOM-killed, so
    the user can see which plan died and how. What must not follow is an
    evidence row with an empty payload, which would be a citation to a
    measurement that never happened.
    """
    dead = ExperimentMetrics(
        experiment_id=uuid4(),
        plan_version_id=uuid4(),
        kind="CANDIDATE",
        model_key="logistic_regression",
        primary_metric="pr_auc",
        executor_version="unknown",
        sandbox_image="sandbox:pinned",
        folds=[],
    )

    assert performance_evidence(dead) is None


# --- comparison ---------------------------------------------------------------


def test_a_better_candidate_supports_the_claim() -> None:
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.80, 0.82, 0.84]),
        baseline=_experiment(kind="BASELINE", values=[0.50, 0.50, 0.50]),
    )

    assert outcome is not None
    assert outcome.relation == "SUPPORTS"
    assert outcome.paired is True
    assert outcome.evidence.payload["candidate_scored_better"] is True
    assert outcome.evidence.payload["folds_favouring_candidate"] == 3
    assert outcome.evidence.payload["delta"] == pytest.approx(0.32)


def test_a_worse_candidate_contradicts_the_claim_its_own_author_wrote() -> None:
    """The week's whole idea, in one assertion.

    The claim text is prose a language model wrote. The relation is the sign
    of a subtraction. A model that oversold itself gets a CONTRADICTS edge
    against its own sentence, written by code it cannot reach.
    """
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.40, 0.41, 0.39]),
        baseline=_experiment(kind="BASELINE", values=[0.50, 0.50, 0.50]),
    )

    assert outcome is not None
    assert outcome.relation == "CONTRADICTS"
    assert outcome.evidence.payload["candidate_scored_better"] is False


def test_lower_is_better_metrics_are_not_inverted() -> None:
    """`rmse` improves by going *down*, and the registry is what says so.

    This is the test that would fail if anyone hard-coded "higher wins". The
    candidate's raw delta is negative and the comparison still SUPPORTS,
    because `resolve_metric("rmse").greater_is_better` is False.
    """
    outcome = comparison_evidence(
        candidate=_experiment(metric="rmse", values=[10.0, 11.0, 9.0]),
        baseline=_experiment(kind="BASELINE", metric="rmse", values=[20.0, 21.0, 19.0]),
    )

    assert outcome is not None
    assert outcome.evidence.payload["delta"] < 0
    assert outcome.signed_delta > 0
    assert outcome.relation == "SUPPORTS"
    assert outcome.evidence.payload["greater_is_better"] is False


def test_a_tie_does_not_support_a_claim_of_superiority() -> None:
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.50, 0.50]),
        baseline=_experiment(kind="BASELINE", values=[0.50, 0.50]),
    )

    assert outcome is not None
    assert outcome.signed_delta == 0.0
    assert outcome.relation == "CONTRADICTS"


def test_folds_are_paired_by_index_and_never_by_position() -> None:
    """Two lists of the same length are not the same folds.

    A positional `zip` would produce a number that looks exactly like a paired
    comparison while differencing fold 0 against fold 3 — the kind of bug that
    never raises and quietly makes every comparison meaningless. Here the
    baseline ran folds 3-5, so there is nothing to pair with, and the payload
    says `paired: false` instead of inventing pairs.
    """
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.8, 0.9, 1.0], fold_indexes=[0, 1, 2]),
        baseline=_experiment(kind="BASELINE", values=[0.5, 0.5, 0.5], fold_indexes=[3, 4, 5]),
    )

    assert outcome is not None
    assert outcome.paired is False
    assert outcome.evidence.payload["per_fold_signed_delta"] == []
    assert outcome.evidence.payload["folds_compared"] == 0
    # It still reports a direction, from the difference of means — which is a
    # weaker estimate, which is exactly why the payload labels it.
    assert outcome.relation == "SUPPORTS"


def test_a_holdout_run_is_never_paired() -> None:
    """`fold_index IS NULL` means a holdout run; it has no partner by definition."""
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.9], fold_indexes=[None]),
        baseline=_experiment(kind="BASELINE", values=[0.5], fold_indexes=[None]),
    )

    assert outcome is not None
    assert outcome.paired is False


def test_two_experiments_measured_on_different_metrics_are_not_compared() -> None:
    assert (
        comparison_evidence(
            candidate=_experiment(metric="pr_auc"),
            baseline=_experiment(kind="BASELINE", metric="f1"),
        )
        is None
    )


def test_the_comparison_key_names_both_sides() -> None:
    """So a second candidate against the same baseline is a different row."""
    candidate, baseline = uuid4(), uuid4()

    outcome = comparison_evidence(
        candidate=_experiment(experiment_id=candidate),
        baseline=_experiment(kind="BASELINE", experiment_id=baseline, values=[0.5, 0.5, 0.5]),
    )

    assert outcome is not None
    assert outcome.evidence.derivation_key == f"MODEL_COMPARISON:{candidate}:{baseline}"


# --- leakage and profile ------------------------------------------------------


def test_a_leakage_signal_credits_the_detector_not_the_deriver() -> None:
    """Provenance that named the wrong tool would be a lie in the one field for it.

    The deriver reshaped this row. It did not discover the leak — a week-5
    detector did, at a version the evaluation harness scored — so `tool` and
    `tool_version` are the detector's.
    """
    finding = DatasetFinding(
        id=uuid4(),
        dataset_version_id=uuid4(),
        code="TEMPORAL_LEAK",
        severity="critical",
        column_name="account_closed_date",
        confidence=0.97,
        detail={"reason": "values occur after the prediction time"},
        detector="temporal_leakage",
        detector_version="1.1.0",
        created_at=datetime.now(UTC),
    )

    evidence = leakage_evidence(finding)

    assert evidence.tool == "temporal_leakage"
    assert evidence.tool_version == "1.1.0"
    assert evidence.tool_version != EVIDENCE_DERIVER_VERSION
    assert evidence.derivation_key == f"LEAKAGE_SIGNAL:{finding.id}"
    assert evidence.payload["column"] == "account_closed_date"


def test_the_profile_summary_carries_the_class_balance() -> None:
    evidence = profile_evidence(
        profile={
            "row_count": 50_000,
            "column_count": 23,
            "duplicate_row_count": 0,
            "columns": [
                {
                    "name": "churn",
                    "missing_rate": 0.0,
                    "top_values": [
                        {"value": "0", "count": 48_450},
                        {"value": "1", "count": 1_550},
                    ],
                },
            ],
        },
        profiler_version="1.2.0",
        target="churn",
    )

    assert evidence.kind == "DATASET_PROFILE"
    assert evidence.tool_version == "1.2.0"
    assert evidence.payload["row_count"] == 50_000
    assert evidence.payload["minority_class_share"] == pytest.approx(0.031)


def test_an_unmeasurable_class_balance_is_reported_as_unknown() -> None:
    """`None`, not a guess.

    The same rule plan validation follows: a number nobody measured must not
    be the reason a verdict goes one way, and `None` is what makes week 11
    unable to pretend otherwise.
    """
    evidence = profile_evidence(
        profile={"row_count": 10, "column_count": 2, "columns": [{"name": "churn"}]},
        profiler_version="1.2.0",
        target="churn",
    )

    assert evidence.payload["minority_class_share"] is None


def test_the_same_fold_index_on_a_different_split_is_not_a_pair() -> None:
    """The defect Sri's answer surfaced, now a test.

    Fold 0 of a 3-way split and fold 0 of a 5-way split share an integer and
    nothing else — different rows, different sizes, no pairing relationship.
    Differencing them produced a number carrying `paired: true`, which is
    worse than no comparison at all: it claims a precision it does not have.
    """
    outcome = comparison_evidence(
        candidate=_experiment(
            values=[0.8, 0.9, 1.0, 0.85, 0.95],
            validation_spec={"strategy": "stratified_kfold", "n_splits": 5, "random_seed": 42},
        ),
        baseline=_experiment(
            kind="BASELINE",
            values=[0.5, 0.5, 0.5],
            validation_spec={"strategy": "stratified_kfold", "n_splits": 3, "random_seed": 42},
        ),
    )

    assert outcome is not None
    assert outcome.paired is False
    assert outcome.evidence.payload["pairing"] == "validation_differs"
    assert outcome.evidence.payload["per_fold_signed_delta"] == []
    # It still reports a direction, from the difference of means — the weaker
    # estimate, which is exactly what `pairing` is there to disclose.
    assert outcome.relation == "SUPPORTS"


def test_a_different_seed_is_a_different_split() -> None:
    """Same strategy, same n_splits, different shuffle seed: different rows.

    The subtler half of the same bug. Nothing about the shape of the two
    experiments looks wrong, and fold counts match — so an index-only pairing
    would report `paired: true` with complete confidence.
    """
    outcome = comparison_evidence(
        candidate=_experiment(
            values=[0.8, 0.9, 1.0],
            validation_spec={"strategy": "stratified_kfold", "n_splits": 3, "random_seed": 42},
        ),
        baseline=_experiment(
            kind="BASELINE",
            values=[0.5, 0.5, 0.5],
            validation_spec={"strategy": "stratified_kfold", "n_splits": 3, "random_seed": 7},
        ),
    )

    assert outcome is not None
    assert outcome.paired is False
    assert outcome.evidence.payload["pairing"] == "validation_differs"


def test_an_unknown_split_is_not_treated_as_a_matching_one() -> None:
    """A missing validation spec fails closed.

    An unknown split is not a matching split, and the failure that matters is
    claiming a pairing that does not exist.
    """
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.8, 0.9], validation_spec={}),
        baseline=_experiment(kind="BASELINE", values=[0.5, 0.5], validation_spec={}),
    )

    assert outcome is not None
    assert outcome.paired is False
    assert outcome.evidence.payload["pairing"] == "validation_differs"


def test_a_lost_fold_still_pairs_on_what_survived() -> None:
    """Same split, but the candidate's container died on fold 2.

    Pairing covers the two folds both measured; the per-side summaries still
    cover everything each of them measured. That is why `delta` and
    `signed_delta` can disagree, and why `folds_compared` is in the payload.
    """
    spec = {"strategy": "stratified_kfold", "n_splits": 3, "random_seed": 42}
    outcome = comparison_evidence(
        candidate=_experiment(values=[0.8, 0.9], fold_indexes=[0, 1], validation_spec=spec),
        baseline=_experiment(
            kind="BASELINE", values=[0.5, 0.5, 0.5], fold_indexes=[0, 1, 2], validation_spec=spec
        ),
    )

    assert outcome is not None
    assert outcome.paired is True
    assert outcome.evidence.payload["pairing"] == "by_fold_index"
    assert outcome.evidence.payload["folds_compared"] == 2
    assert outcome.evidence.payload["candidate"]["n_folds"] == 2
    assert outcome.evidence.payload["baseline"]["n_folds"] == 3
