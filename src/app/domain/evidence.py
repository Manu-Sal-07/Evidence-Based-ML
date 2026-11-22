"""Turning measurements into evidence.

`data-model.md` §3.5 and CONTEXT.md §31-34. Week 9 ended with rows in
`metrics`: `pr_auc = 0.83` on fold 3 of experiment X. **A number is not
evidence.** Evidence is a number plus its provenance plus the question it
answers, frozen at the moment it was derived — which is what makes it
citable, and citability is the whole product.

Everything in this module is deterministic and pure. It takes plain values in
and returns plain values out; it opens no session, calls no model and knows
nothing about Postgres. That is not architectural tidiness for its own sake:
the prime directive says *deterministic code calculates, the LLM writes prose
only*, and the only way to keep that honest is for the calculation to live
somewhere an LLM adapter cannot be injected.

**Why this is `domain/` and not `ml/`.** No ML library is involved — the
statistics here are a mean, a sample standard deviation and a subtraction,
all of which `statistics` in the standard library does correctly. More
importantly, "what counts as evidence and what provenance must it carry" is
the central contract of this system, and week 11's deterministic verdict
policy is domain policy that has to read these types. Putting them in `ml/`
would mean the innermost concept of the product lived in an outer module.

**The one thing this module deliberately does not do is judge.** A comparison
says the candidate scored higher or it did not; it does not say the
difference is *meaningful*. That is week 11's Skeptic, and separating the two
is what stops "+0.0001 beats the baseline" from becoming a supported claim by
arithmetic accident. So the payload carries the per-fold spread — everything
the Skeptic needs to disagree with the direction — and stops there.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from app.domain.entities import DatasetFinding, ExperimentKind
from app.domain.model_registry import resolve_metric
from app.domain.plan_validation import minority_class_share

# Bumped when the shape or the arithmetic of a payload changes. Stored on
# every derived row as `tool_version`, for the same reason `detector_version`
# is stored on a finding and `executor_version` on an experiment: a stored
# number is only evidence if you can say which code produced it. Two evidence
# rows that disagree are a mystery without this column and a changelog entry
# with it.
EVIDENCE_DERIVER_VERSION = "1.0.0"

#: The kinds week 10 emits. A closed set mirrored by no CHECK constraint on
#: purpose — see the migration: `kind` is open in the database because the
#: Skeptic and Decision agents add kinds in week 11, and a closed set that
#: needs a migration per new kind would make the evidence table the thing
#: everyone has to ask permission from.
EvidenceKind = Literal[
    "MODEL_PERFORMANCE",
    "MODEL_COMPARISON",
    "LEAKAGE_SIGNAL",
    "DATASET_PROFILE",
]

#: The two ways a piece of evidence can bear on a claim. Two, not three:
#: there is no NEUTRAL, because evidence that bears on nothing is evidence
#: that should not have been linked.
EvidenceRelation = Literal["SUPPORTS", "CONTRADICTS"]


# --- inputs -------------------------------------------------------------------


@dataclass(frozen=True)
class FoldMetrics:
    """Every metric measured on one fold of one experiment.

    `fold_index` is `None` for a holdout or aggregate run, matching
    `experiment_runs.fold_index`. It is carried rather than discarded because
    it is what decides whether a comparison can be *paired*, and pairing is
    the difference between comparing two distributions and comparing two
    numbers.
    """

    fold_index: int | None
    metrics: Mapping[str, float]


@dataclass(frozen=True)
class ExperimentMetrics:
    """One experiment's measurements, with the identity that makes them citable.

    Assembled by the application layer from `experiments`, `experiment_runs`
    and `metrics`. This module never reads a row; it is handed the values so
    that every derivation below is testable with three lines of literals.
    """

    experiment_id: UUID
    plan_version_id: UUID
    kind: ExperimentKind
    model_key: str
    primary_metric: str
    #: From `experiments`, carried into `parameters` so a stored payload can
    #: name the code and the image that produced its numbers.
    executor_version: str
    sandbox_image: str
    validation_spec: Mapping[str, Any] = field(default_factory=dict)
    folds: Sequence[FoldMetrics] = ()

    @property
    def measured_folds(self) -> list[FoldMetrics]:
        """Folds that actually produced the primary metric.

        A container that was OOM-killed leaves an `experiment_runs` row with
        no metrics — a recorded experiment with nothing measured. Those folds
        are dropped here rather than defaulted to zero, because a zero is a
        measurement and this is the absence of one.
        """
        return [fold for fold in self.folds if self.primary_metric in fold.metrics]


# --- outputs ------------------------------------------------------------------


@dataclass(frozen=True)
class MetricSummary:
    """One metric aggregated across folds.

    The mean is stored **beside** the spread, never instead of it. An average
    written at derivation time with the folds thrown away is precisely the
    failure `data-model.md` §3.4 built `experiment_runs` to avoid, and it
    would be undone here if this struct held only `mean`.
    """

    name: str
    mean: float
    #: Sample standard deviation (n-1), or 0.0 for a single fold. Sample
    #: rather than population because five folds are a sample of the training
    #: procedure's behaviour, not the whole population of it; `statistics`
    #: raises on n < 2, so the single-fold case is handled explicitly instead
    #: of being reported as a spread of zero that was never measured.
    stdev: float
    minimum: float
    maximum: float
    n_folds: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
            "n_folds": self.n_folds,
        }


@dataclass(frozen=True)
class DerivedEvidence:
    """One evidence row, before it has an id or a transaction.

    `derivation_key` is the idempotency key, and it is the reason this is a
    struct rather than a dict: the key must be computed from the same inputs
    as the payload, in the same place, or a redelivered job writes a second
    row that says the same thing and the Skeptic counts one fact twice.
    """

    kind: EvidenceKind
    derivation_key: str
    payload: dict[str, Any]
    tool: str
    tool_version: str
    parameters: dict[str, Any] = field(default_factory=dict)
    experiment_id: UUID | None = None


@dataclass(frozen=True)
class ComparisonOutcome:
    """The result of putting a candidate next to its baseline.

    Separate from the evidence payload it becomes, because the *link* into
    the claim graph is decided from these fields, and a relation decided by
    reading a JSON document back out of a dict is a relation decided by
    string handling.
    """

    signed_delta: float
    paired: bool
    relation: EvidenceRelation
    evidence: DerivedEvidence


# --- derivation ---------------------------------------------------------------


def summarize(name: str, values: Sequence[float]) -> MetricSummary:
    """Aggregate one metric's per-fold values.

    Raises on an empty sequence rather than returning zeros: "no folds
    produced this metric" and "every fold produced 0.0" are different facts,
    and a function that flattens them into one number would put a fabricated
    measurement into the citation layer. Callers filter first.
    """
    if not values:
        raise ValueError(f"cannot summarize {name!r}: no measured folds")
    return MetricSummary(
        name=name,
        mean=statistics.fmean(values),
        stdev=statistics.stdev(values) if len(values) > 1 else 0.0,
        minimum=min(values),
        maximum=max(values),
        n_folds=len(values),
    )


def performance_evidence(experiment: ExperimentMetrics) -> DerivedEvidence | None:
    """MODEL_PERFORMANCE: what one experiment scored, per metric, across folds.

    Returns `None` when nothing was measured. A failed experiment is still a
    recorded experiment — week 9 was deliberate about that — but it is not
    evidence *of a score*, and inventing an empty payload for it would put a
    citable row behind a claim about a number that does not exist.
    """
    folds = experiment.measured_folds
    if not folds:
        return None

    names = sorted({name for fold in folds for name in fold.metrics})
    summaries = {
        name: summarize(name, [fold.metrics[name] for fold in folds if name in fold.metrics])
        for name in names
    }

    return DerivedEvidence(
        kind="MODEL_PERFORMANCE",
        derivation_key=f"MODEL_PERFORMANCE:{experiment.experiment_id}",
        payload={
            "model_key": experiment.model_key,
            "experiment_kind": experiment.kind,
            "primary_metric": experiment.primary_metric,
            "n_folds": len(folds),
            "fold_indexes": [fold.fold_index for fold in folds],
            "metrics": {name: summary.as_payload() for name, summary in summaries.items()},
        },
        tool="evidence_deriver",
        tool_version=EVIDENCE_DERIVER_VERSION,
        # §32's "where did this come from". The deriver produced the shape;
        # the executor and the image produced the numbers, and a payload that
        # named only the former would be provenance for the wrong step.
        parameters={
            "executor_version": experiment.executor_version,
            "sandbox_image": experiment.sandbox_image,
            "validation": dict(experiment.validation_spec),
            "plan_version_id": str(experiment.plan_version_id),
        },
        experiment_id=experiment.experiment_id,
    )


def comparison_evidence(
    *, candidate: ExperimentMetrics, baseline: ExperimentMetrics
) -> ComparisonOutcome | None:
    """MODEL_COMPARISON: did the candidate beat the floor, and by how much?

    Three decisions here are worth being able to defend out loud.

    **The direction comes from the registry, never from the sign.**
    `greater_is_better` is a field on `MetricSpec` for exactly this moment: on
    `rmse` a *lower* number is the better one, and code that assumed "higher
    wins" would report every regression improvement as a regression. The raw
    delta is stored as measured and the *signed* delta — positive means
    better, whatever the metric — is what the relation reads.

    **The comparison is paired only when the two ran the same split.** When
    both experiments used the same strategy, the same `n_splits`, the same
    shuffle and the same seed, fold *i* of the candidate and fold *i* of the
    baseline are the same rows. Differencing them per fold removes the
    fold-to-fold difficulty that both models faced and leaves the difference
    between the *models* — a far tighter estimate than subtracting two means.

    **`fold_index` equality is not by itself evidence of that**, which is the
    trap this function originally fell into. Fold 0 of a 3-way split and fold
    0 of a 5-way split share an integer and nothing else: different rows,
    different sizes, no pairing relationship at all. Differencing them
    produces a number that carries `paired: true` and means nothing — worse
    than reporting no comparison, because it claims a precision it does not
    have. So the validation spec is compared first, and `pairing` says in the
    payload which of the two happened and why.

    **A tie contradicts.** A claim of superiority is not supported by an
    identical score, and the schema offers only SUPPORTS and CONTRADICTS.
    """
    metric = candidate.primary_metric
    if metric != baseline.primary_metric:
        # Comparing a candidate's pr_auc against a baseline's f1 is not a
        # comparison. Both specs went through the same plan validation, so
        # this is a guard against a future bug, not an expected branch.
        return None

    candidate_folds = candidate.measured_folds
    baseline_folds = baseline.measured_folds
    if not candidate_folds or not baseline_folds:
        return None

    candidate_summary = summarize(metric, [fold.metrics[metric] for fold in candidate_folds])
    baseline_summary = summarize(metric, [fold.metrics[metric] for fold in baseline_folds])

    direction = 1.0 if resolve_metric(metric).greater_is_better else -1.0

    if not _same_split(candidate, baseline):
        pairing = "validation_differs"
        paired_deltas: list[tuple[int, float]] = []
    else:
        paired_deltas = _paired_deltas(metric, candidate_folds, baseline_folds)
        pairing = "by_fold_index" if paired_deltas else "no_common_folds"

    if paired_deltas:
        per_fold_signed = [delta * direction for _index, delta in paired_deltas]
        signed_delta = statistics.fmean(per_fold_signed)
        delta_stdev = statistics.stdev(per_fold_signed) if len(per_fold_signed) > 1 else 0.0
        paired = True
    else:
        per_fold_signed = []
        signed_delta = (candidate_summary.mean - baseline_summary.mean) * direction
        delta_stdev = 0.0
        paired = False

    relation: EvidenceRelation = "SUPPORTS" if signed_delta > 0 else "CONTRADICTS"

    evidence = DerivedEvidence(
        kind="MODEL_COMPARISON",
        derivation_key=(f"MODEL_COMPARISON:{candidate.experiment_id}:{baseline.experiment_id}"),
        payload={
            "metric": metric,
            "greater_is_better": direction > 0,
            "candidate": {
                "experiment_id": str(candidate.experiment_id),
                "model_key": candidate.model_key,
                **candidate_summary.as_payload(),
            },
            "baseline": {
                "experiment_id": str(baseline.experiment_id),
                "model_key": baseline.model_key,
                **baseline_summary.as_payload(),
            },
            # As measured, in the metric's own units and sign. Kept next to
            # `signed_delta` rather than replaced by it so a reader never has
            # to reverse a convention to recover the number they can check
            # against the metrics table by hand.
            #
            # **`delta` and `signed_delta` can legitimately disagree**, and a
            # reader has to know which is which. `delta` is the difference of
            # the two summaries, each averaged over *every* fold that
            # experiment measured. `signed_delta` is the mean of the *paired*
            # per-fold differences. They part company when one side lost a
            # fold — a container that died on fold 3 — because the summary
            # still covers four folds while the pairing covers three.
            # `n_folds` on each side and `folds_compared` are what say so.
            "delta": candidate_summary.mean - baseline_summary.mean,
            "signed_delta": signed_delta,
            "paired": paired,
            # Why the comparison is or is not paired: `by_fold_index`,
            # `validation_differs`, or `no_common_folds`. Recorded rather than
            # left to be inferred from `paired: false`, because "these ran
            # different splits" and "one of them was a holdout run" are
            # different facts about how much the number is worth.
            "pairing": pairing,
            "per_fold_signed_delta": per_fold_signed,
            # The spread of the *differences*, not of either score. This is
            # the number week 11 weighs the delta against, and it is the only
            # honest answer to "is 1.5% real?".
            "signed_delta_stdev": delta_stdev,
            "folds_favouring_candidate": sum(1 for value in per_fold_signed if value > 0),
            "folds_compared": len(per_fold_signed) if paired else 0,
            # Said in the payload, not left to be inferred from a positive
            # number. Week 11 reads this; a human reads it too.
            "candidate_scored_better": signed_delta > 0,
        },
        tool="evidence_deriver",
        tool_version=EVIDENCE_DERIVER_VERSION,
        parameters={
            "executor_version": candidate.executor_version,
            "sandbox_image": candidate.sandbox_image,
            "baseline_experiment_id": str(baseline.experiment_id),
        },
        experiment_id=candidate.experiment_id,
    )
    return ComparisonOutcome(
        signed_delta=signed_delta, paired=paired, relation=relation, evidence=evidence
    )


def leakage_evidence(finding: DatasetFinding) -> DerivedEvidence:
    """LEAKAGE_SIGNAL: one week-5 finding, promoted to a citable row.

    This looks like duplication of `dataset_findings` and is not. A finding is
    a fact about a **dataset version**; evidence is a citation inside **one
    investigation**, carrying the execution and the question it bore on. Week
    11's Decision agent must be able to say "I did not recommend this plan"
    and name an evidence id — `cited_evidence` in §3.6 is a `UUID[]` into
    `evidence`, not into `dataset_findings`, so a finding that never becomes
    evidence is a reason that cannot be cited.

    `tool` and `tool_version` are the **detector's**, not the deriver's. The
    deriver reshaped this row; it did not discover the leak, and claiming
    otherwise would make the provenance a lie in the one field it exists for.
    """
    return DerivedEvidence(
        kind="LEAKAGE_SIGNAL",
        derivation_key=f"LEAKAGE_SIGNAL:{finding.id}",
        payload={
            "code": finding.code,
            "severity": finding.severity,
            "column": finding.column_name,
            "confidence": finding.confidence,
            "detail": finding.detail,
            "finding_id": str(finding.id),
        },
        tool=finding.detector,
        tool_version=finding.detector_version,
        parameters={"dataset_finding_id": str(finding.id)},
    )


def profile_evidence(
    *, profile: Mapping[str, Any], profiler_version: str, target: str | None
) -> DerivedEvidence:
    """DATASET_PROFILE: the shape of the data every other row was measured on.

    A **summary**, not a copy. The full profile is a large immutable JSONB
    document one indexed lookup away by `dataset_version_id`, and duplicating
    it here would put a second copy of unchanging data in every investigation
    for no query it makes possible.

    What is copied is the handful of numbers a verdict gets argued about: how
    many rows, how many columns, and how rare the minority class is. Week
    11's "was this metric appropriate for the class balance" check has to cite
    an evidence id, and without this row its most important finding would be
    the one finding with nothing behind it.
    """
    columns = {str(column.get("name")): column for column in profile.get("columns", [])}
    target_column = columns.get(target) if target else None

    return DerivedEvidence(
        kind="DATASET_PROFILE",
        derivation_key="DATASET_PROFILE",
        payload={
            "row_count": profile.get("row_count"),
            "column_count": profile.get("column_count"),
            "duplicate_row_count": profile.get("duplicate_row_count"),
            "duplicate_row_rate": profile.get("duplicate_row_rate"),
            "target": target,
            # `None` when the profile cannot answer — a target whose classes
            # were not counted. Reported as unknown rather than guessed, the
            # same rule `minority_class_share` follows for plan validation.
            "minority_class_share": minority_class_share(target_column),
            "target_missing_rate": (target_column or {}).get("missing_rate"),
        },
        tool="dataset_profiler",
        tool_version=profiler_version,
    )


def _same_split(candidate: ExperimentMetrics, baseline: ExperimentMetrics) -> bool:
    """Did these two experiments partition the data the same way?

    Compares the stored `validation_spec` — strategy, `n_splits`, `shuffle`
    and `random_seed` — because that document is what `ml/training.py` builds
    the splitter from. If the two agree, equal `fold_index` means equal rows;
    if they disagree, it means nothing at all.

    An empty spec on either side returns False rather than True. An unknown
    split is not a matching split, and the failure that matters here is
    claiming a pairing that does not exist.
    """
    if not candidate.validation_spec or not baseline.validation_spec:
        return False
    return dict(candidate.validation_spec) == dict(baseline.validation_spec)


def _paired_deltas(
    metric: str, candidate: Sequence[FoldMetrics], baseline: Sequence[FoldMetrics]
) -> list[tuple[int, float]]:
    """Per-fold `candidate - baseline`, for folds both actually ran.

    Keyed by `fold_index`, never by position. Two lists that happen to be the
    same length are not the same folds, and a positional zip would produce a
    number that looks exactly like a paired comparison while comparing fold 1
    against fold 4. Folds with a `None` index are excluded: a holdout run has
    no partner to pair with by definition.

    Callers must have checked `_same_split` first. This function trusts that
    equal indexes mean equal rows, and that is only true once the two
    validation specs are known to agree.
    """
    baseline_by_fold = {
        fold.fold_index: fold.metrics[metric]
        for fold in baseline
        if fold.fold_index is not None and metric in fold.metrics
    }
    deltas: list[tuple[int, float]] = []
    for fold in candidate:
        if fold.fold_index is None or metric not in fold.metrics:
            continue
        other = baseline_by_fold.get(fold.fold_index)
        if other is None:
            continue
        deltas.append((fold.fold_index, fold.metrics[metric] - other))
    return sorted(deltas)
