"""The Skeptic: a check registry, and a verdict policy that reads only findings.

`00 scope and plan.md` §3.2 is the correction this module exists to satisfy:
CONTEXT.md §35 could be read as the Skeptic Agent *choosing* a verdict, and if
an LLM ever chose it, the verdict would be unreliable in exactly the
situations this product exists for. The fix is the pipeline this file
implements literally:

    Check registry (deterministic)        -> list[SkepticFinding]
    Verdict policy (deterministic rules)  -> Verdict
    LLM                                    -> prose explanation only

Every check is a small class implementing one method — the same Open/Closed
shape `ml/leakage.py`'s detector registry uses, "kept deliberately consistent
so the two read the same way." Adding a ninth check must not mean editing the
eighth, and it must not mean touching `decide_verdict` at all: the policy
reads `list[SkepticFinding]` and nothing else, which is what makes it
testable with a handful of literal findings and no database, no evidence rows,
and no LLM.

**Why this lives in `domain/` and not `ml/`.** Nothing here touches a
DataFrame or a model. It is policy over dictionaries — the same reasoning
`plan_validation.py` gives for its own home — and it is the policy the whole
product's trust claim rests on, which is exactly the kind of rule `domain/`
exists to hold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from uuid import UUID

from app.domain.entities import Evidence, Severity
from app.domain.model_registry import RANDOM_SPLIT_STRATEGIES, resolve_metric
from app.domain.plan_spec import PlanSpec
from app.domain.significance import Significance, paired_significance

# Bumped whenever a check's output or the verdict table changes for
# unchanged input. Stored on every report as `policy_version`, for the same
# reason `detector_version` is stored on a leakage finding: "a verdict from
# six weeks ago can be re-derived from its findings using the rules that were
# actually in force at the time" (`data-model.md` §3.6).
POLICY_VERSION = "1.0.0"

Verdict = Literal["SUPPORTED", "WEAKLY_SUPPORTED", "UNSUPPORTED", "CONTRADICTED"]

# A candidate is judged fragile on a reported metric below this minority-class
# share, same as `plan_validation.py`'s `_IMBALANCE_THRESHOLD`. Kept as its
# own named constant rather than imported, because the two rules are allowed
# to diverge even though they start at the same number: one is a hard gate on
# the *primary* metric before anything runs, this one is an advisory check
# against *every reported* metric after the fact.
_METRIC_CAUTION_IMBALANCE_THRESHOLD = 0.35

# A primary-metric mean above this, on a metric bounded near 1.0, is treated
# as suspiciously perfect rather than simply good. Assumes every
# `greater_is_better` metric currently in `model_registry.METRICS` is bounded
# near the unit interval (roc_auc, pr_auc, f1, precision, recall,
# balanced_accuracy, accuracy all are) — an unbounded `greater_is_better`
# metric added later would need this check revisited.
_SUSPICIOUSLY_PERFECT_SCORE = 0.995

# A candidate's own across-fold variation this high, relative to its mean, is
# a coefficient of variation worth a caution regardless of the comparison.
_HIGH_COEFFICIENT_OF_VARIATION = 0.5

# Above this share of duplicate rows, cross-validation scores are at real risk
# of inflation from near-identical rows landing in both the train and the
# test fold of the same split.
_DUPLICATE_ROW_RATE_CAUTION = 0.05


@dataclass(frozen=True)
class SkepticFinding:
    """One observation from one check.

    The exact shape `00 scope and plan.md` §3.2 names:
    `Finding(severity, code, evidence_ref)`. `check` and `message` are added
    for the same reason `PlanIssue` carries both a `code` and a `message` —
    the code is what tests and the policy key off, the message is what a
    human reads — and `detail` carries whatever numbers justify the finding,
    so a reader never has to take `message`'s word for it.
    """

    check: str
    code: str
    severity: Severity
    message: str
    evidence_id: UUID | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SkepticContext:
    """Everything a check is allowed to see.

    Bundled into one object for the same reason `LeakageContext` is: a
    check's signature never changes when a new input is needed, and a check
    that does not care about a field never has to accept it. Built by
    `application/skeptic.py` from evidence rows that already exist —
    **nothing here computes a number**; every value was measured in week 9 or
    derived in week 10, and this module only reasons about what those numbers
    mean.
    """

    investigation_id: UUID
    # The approved candidate's spec, not the baseline's — every check that
    # reads `plan` (leakage residual, metric appropriateness, validation
    # strategy) is asking "was the thing that got recommended sound", and the
    # baseline's spec answers a different question.
    plan: PlanSpec
    time_column: str | None
    comparison: Evidence | None = None
    candidate_performance: Evidence | None = None
    baseline_performance: Evidence | None = None
    leakage_signals: tuple[Evidence, ...] = ()
    profile: Evidence | None = None


class SkepticCheck(Protocol):
    """One check. `code` names it in every finding it produces."""

    code: str

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]: ...


# --- the checks -----------------------------------------------------------


class ComparisonCheck:
    """Is there a candidate-vs-baseline comparison to reason about at all?

    Covers CONTEXT.md §35's "Baseline" category, and also the direction of
    the effect — the two are one question in practice: without a comparison
    there is no direction, and `decide_verdict` needs both from one place.

    The `critical` branch is not defensive theatre it never expects to use.
    It is reachable: a reviewer can approve a plan whose spec `is_baseline`
    is true directly (declining every candidate), and `ExecutionService`
    then runs exactly one experiment with nothing to compare it against —
    week 10's `collect_evidence` writes no claim in that case, because
    nothing was proposed for it to cite. The Skeptic still runs, finds
    nothing to judge, and says so honestly rather than reporting a verdict
    on a comparison that never happened.
    """

    code = "comparison"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.comparison is None:
            return [
                SkepticFinding(
                    check=self.code,
                    code="NO_COMPARISON",
                    severity="critical",
                    message=(
                        "no baseline comparison exists for the approved plan; "
                        "either nothing was proposed as a candidate, or the "
                        "approved plan was itself the baseline"
                    ),
                )
            ]

        payload = ctx.comparison.payload
        better = bool(payload.get("candidate_scored_better"))
        findings = [
            SkepticFinding(
                check=self.code,
                code="CANDIDATE_OUTPERFORMED_BASELINE"
                if better
                else "CANDIDATE_DID_NOT_OUTPERFORM_BASELINE",
                severity="info",
                message=(
                    f"candidate {'beat' if better else 'did not beat'} the baseline on "
                    f"{payload.get('metric')} (signed delta {payload.get('signed_delta')})"
                ),
                evidence_id=ctx.comparison.id,
                detail={
                    "metric": payload.get("metric"),
                    "signed_delta": payload.get("signed_delta"),
                },
            )
        ]

        if payload.get("pairing") != "by_fold_index":
            findings.append(
                SkepticFinding(
                    check=self.code,
                    code="COMPARISON_NOT_PAIRED",
                    severity="warning",
                    message=(
                        "the candidate and baseline did not run a comparable split, so "
                        "the comparison is a difference of means rather than a paired "
                        "test and no significance test can run on it"
                    ),
                    evidence_id=ctx.comparison.id,
                    detail={"pairing": payload.get("pairing")},
                )
            )

        return findings


class StatisticalSignificanceCheck:
    """Is the observed difference distinguishable from noise?

    CONTEXT.md §35's example verdict — "Observed Difference: 0.7%, Statistical
    Test: p = 0.18, Verdict: UNSUPPORTED" — is this check plus `decide_verdict`
    reading its output. `domain/significance.py` carries the actual
    computation; this class only decides what counts as an input and how to
    report the result as a finding.
    """

    code = "statistical_significance"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.comparison is None:
            return []
        payload = ctx.comparison.payload
        if payload.get("pairing") != "by_fold_index":
            return [
                SkepticFinding(
                    check=self.code,
                    code="SIGNIFICANCE_NOT_COMPUTABLE",
                    severity="info",
                    message="no paired folds exist to test, so significance cannot be assessed",
                    evidence_id=ctx.comparison.id,
                )
            ]

        deltas = [float(v) for v in payload.get("per_fold_signed_delta", [])]
        result = paired_significance(deltas)
        if not result.computable:
            return [
                SkepticFinding(
                    check=self.code,
                    code="SIGNIFICANCE_NOT_COMPUTABLE",
                    severity="info",
                    message=f"only {result.n} paired fold(s) available; at least 2 are needed",
                    evidence_id=ctx.comparison.id,
                    detail={"n": result.n},
                )
            ]
        return [self._finding(ctx, result)]

    def _finding(self, ctx: SkepticContext, result: Significance) -> SkepticFinding:
        assert ctx.comparison is not None and result.p_value is not None
        detail = {
            "p_value": round(result.p_value, 6),
            "t_statistic": None if result.t_statistic is None else round(result.t_statistic, 6),
            "degrees_of_freedom": result.degrees_of_freedom,
            "alpha": result.alpha,
        }
        if result.significant:
            return SkepticFinding(
                check=self.code,
                code="STATISTICALLY_SIGNIFICANT_DIFFERENCE",
                severity="info",
                message=f"the observed difference is significant (p={result.p_value:.4g})",
                evidence_id=ctx.comparison.id,
                detail=detail,
            )
        return SkepticFinding(
            check=self.code,
            code="NOT_STATISTICALLY_SIGNIFICANT",
            severity="warning",
            message=(
                f"the observed difference does not reach significance "
                f"(p={result.p_value:.4g}, alpha={result.alpha}); it could be fold noise"
            ),
            evidence_id=ctx.comparison.id,
            detail=detail,
        )


class VarianceCheck:
    """Does the spread of results undercut confidence in the direction?

    Two independent questions, because they can diverge: the *paired*
    difference can be tight while either model's *own* score bounces around
    a lot across folds, or vice versa. Both are worth knowing, and neither
    implies the other.
    """

    code = "variance"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        findings: list[SkepticFinding] = []
        findings.extend(self._paired_spread(ctx))
        findings.extend(self._own_spread(ctx, ctx.candidate_performance, "candidate"))
        return findings

    def _paired_spread(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.comparison is None:
            return []
        payload = ctx.comparison.payload
        if payload.get("pairing") != "by_fold_index":
            return []
        delta = float(payload.get("signed_delta", 0.0))
        stdev = float(payload.get("signed_delta_stdev", 0.0))
        if delta == 0.0 or stdev < abs(delta):
            return []
        return [
            SkepticFinding(
                check=self.code,
                code="HIGH_FOLD_VARIANCE",
                severity="warning",
                message=(
                    "the spread across folds is at least as large as the mean "
                    "difference itself; some folds likely favoured the other model"
                ),
                evidence_id=ctx.comparison.id,
                detail={"signed_delta": delta, "signed_delta_stdev": stdev},
            )
        ]

    def _own_spread(
        self, ctx: SkepticContext, performance: Evidence | None, label: str
    ) -> list[SkepticFinding]:
        if performance is None:
            return []
        stats = performance.payload.get("metrics", {}).get(ctx.plan.primary_metric)
        if not stats or not stats.get("mean"):
            return []
        mean, stdev = float(stats["mean"]), float(stats["stdev"])
        if mean == 0.0 or (stdev / abs(mean)) < _HIGH_COEFFICIENT_OF_VARIATION:
            return []
        return [
            SkepticFinding(
                check=self.code,
                code="HIGH_CANDIDATE_VARIANCE",
                severity="warning",
                message=(
                    f"the {label}'s own {ctx.plan.primary_metric} varies widely across "
                    f"folds relative to its mean"
                ),
                evidence_id=performance.id,
                detail={"mean": mean, "stdev": stdev},
            )
        ]


class LeakageResidualCheck:
    """Leakage findings that survived into the columns actually trained on.

    Critical leakage is already a hard gate before execution
    (`plan_validation.py::_check_leakage`) — a plan using such a column is
    rejected, never approved, never trained. This check only ever sees what
    that gate *allows through*: warning-severity findings on columns the
    reviewer chose to keep. The critical branch here is defense-in-depth for
    the day that gate has a bug, not a case this check expects to reach.
    """

    code = "leakage_residual"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        features = set(ctx.plan.feature_columns)
        findings: list[SkepticFinding] = []
        for evidence in ctx.leakage_signals:
            column = evidence.payload.get("column")
            if column not in features:
                continue
            severity = evidence.payload.get("severity")
            if severity == "critical":
                findings.append(
                    SkepticFinding(
                        check=self.code,
                        code="UNRESOLVED_CRITICAL_LEAKAGE",
                        severity="critical",
                        message=(
                            f"column {column!r} carries a critical leakage finding and was "
                            "trained on; this should have been blocked before execution"
                        ),
                        evidence_id=evidence.id,
                        detail={"column": column, "finding_code": evidence.payload.get("code")},
                    )
                )
            elif severity == "warning":
                findings.append(
                    SkepticFinding(
                        check=self.code,
                        code="UNRESOLVED_LEAKAGE_SIGNAL",
                        severity="warning",
                        message=(
                            f"column {column!r} carries an unresolved suspected leakage finding"
                        ),
                        evidence_id=evidence.id,
                        detail={"column": column, "finding_code": evidence.payload.get("code")},
                    )
                )
        return findings


class MetricAppropriatenessCheck:
    """Is any *reported* metric fragile under the target's class balance?

    `plan_validation.py` already refuses a fragile *primary* metric before
    execution. This checks every metric in `plan.metrics` — a plan can report
    `accuracy` alongside a sound primary metric, and a reader who only looks
    at the secondary number would get the "95% accuracy" illusion the primary
    gate exists to prevent.
    """

    code = "metric_appropriateness"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.profile is None:
            return []
        share = ctx.profile.payload.get("minority_class_share")
        if share is None or share >= _METRIC_CAUTION_IMBALANCE_THRESHOLD:
            return []

        findings: list[SkepticFinding] = []
        for metric_key in ctx.plan.metrics:
            spec = resolve_metric(str(metric_key))
            if spec.robust_to_imbalance:
                continue
            findings.append(
                SkepticFinding(
                    check=self.code,
                    code="FRAGILE_METRIC_REPORTED",
                    severity="warning",
                    message=(
                        f"{spec.key} is reported at a {share:.1%} minority class; treat it "
                        "with caution alongside the primary metric"
                    ),
                    evidence_id=ctx.profile.id,
                    detail={"metric": spec.key, "minority_class_share": round(float(share), 6)},
                )
            )
        return findings


class ValidationStrategyCheck:
    """Random splitting on temporal data, re-checked against the stored plan.

    `plan_validation.py::_check_validation_strategy` already blocks this
    before execution. Kept here, and expected never to fire, for the reason
    `LeakageResidualCheck`'s critical branch is: Open/Closed says a check
    registry should not need editing when a new rule arrives, and that only
    means something if the checks already here do not quietly assume the
    earlier gate is infallible.
    """

    code = "validation_strategy"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.time_column is None:
            return []
        if str(ctx.plan.validation.strategy) not in RANDOM_SPLIT_STRATEGIES:
            return []
        return [
            SkepticFinding(
                check=self.code,
                code="TEMPORAL_DATA_RANDOMLY_SPLIT",
                severity="critical",
                message=(
                    f"{ctx.plan.validation.strategy} shuffles rows across time on a problem "
                    f"with a prediction cutoff ({ctx.time_column}); this should have been "
                    "blocked before execution"
                ),
                detail={"strategy": str(ctx.plan.validation.strategy)},
            )
        ]


class DegenerateScoreCheck:
    """A suspiciously perfect score, as a proxy for overfitting or leakage.

    **Named for what it actually measures.** CONTEXT.md §35 lists
    "Overfitting" as a check category, and the honest measurement — a gap
    between training and held-out performance — is not available: week 9
    persists only the per-fold *test* metrics (`ml/training.py`), not a
    matching train-side score, so a real train/test gap cannot be computed
    from anything currently stored. A score above 0.995 on a metric bounded
    near 1.0 is worth a second look for the same reason it always is in ML —
    it is a common symptom of both overfitting and residual leakage — but it
    is a symptom, not a measurement of either, and this check's code says
    exactly that rather than borrowing a more impressive name.
    """

    code = "degenerate_score"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.candidate_performance is None:
            return []
        metric_spec = resolve_metric(str(ctx.plan.primary_metric))
        if not metric_spec.greater_is_better:
            return []
        stats = ctx.candidate_performance.payload.get("metrics", {}).get(ctx.plan.primary_metric)
        if not stats:
            return []
        mean = float(stats["mean"])
        if mean <= _SUSPICIOUSLY_PERFECT_SCORE:
            return []
        return [
            SkepticFinding(
                check=self.code,
                code="SUSPICIOUSLY_PERFECT_SCORE",
                severity="warning",
                message=(
                    f"{ctx.plan.primary_metric} averaged {mean:.4f} across folds — a common "
                    "symptom of overfitting or residual leakage, though not proof of either"
                ),
                evidence_id=ctx.candidate_performance.id,
                detail={"metric": ctx.plan.primary_metric, "mean": mean},
            )
        ]


class DatasetProblemsCheck:
    """Structural issues in the data itself, independent of any model.

    Duplicate rows are the concrete case worth naming: a duplicate that lands
    in both the train and the test fold of the same split lets a model
    memorise, and the fold reports an inflated score for a reason that has
    nothing to do with the model. `ml/profiling.py` has measured this rate
    since week 4; nothing before this check has judged it.
    """

    code = "dataset_problems"

    def run(self, ctx: SkepticContext) -> list[SkepticFinding]:
        if ctx.profile is None:
            return []
        rate = ctx.profile.payload.get("duplicate_row_rate")
        if rate is None or rate <= _DUPLICATE_ROW_RATE_CAUTION:
            return []
        return [
            SkepticFinding(
                check=self.code,
                code="HIGH_DUPLICATE_ROW_RATE",
                severity="warning",
                message=(
                    f"{rate:.1%} of rows are duplicates; near-identical rows can land in "
                    "both the train and test side of a split and inflate the score"
                ),
                evidence_id=ctx.profile.id,
                detail={"duplicate_row_rate": round(float(rate), 6)},
            )
        ]


DEFAULT_CHECKS: tuple[SkepticCheck, ...] = (
    ComparisonCheck(),
    StatisticalSignificanceCheck(),
    VarianceCheck(),
    LeakageResidualCheck(),
    MetricAppropriatenessCheck(),
    ValidationStrategyCheck(),
    DegenerateScoreCheck(),
    DatasetProblemsCheck(),
)


def run_checks(
    ctx: SkepticContext, checks: tuple[SkepticCheck, ...] = DEFAULT_CHECKS
) -> list[SkepticFinding]:
    """Run every check and return their findings, sorted deterministically.

    A check that raises is **not** caught here, for the same reason
    `run_detectors` does not catch a detector's exception: a silently
    swallowed failure would present as "nothing to report", which for a
    system whose entire claim is its skepticism is the single most dangerous
    wrong answer available. The caller decides what to do with the
    exception; the job fails loudly.
    """
    findings: list[SkepticFinding] = []
    for check in checks:
        findings.extend(check.run(ctx))
    findings.sort(key=lambda f: (f.check, f.code, str(f.evidence_id or "")))
    return findings


def decide_verdict(findings: Sequence[SkepticFinding]) -> Verdict:
    """The policy: a pure function of findings, and nothing else.

    Four branches, and every one traces to a sentence in CONTEXT.md §35:

    - Any **critical** finding — including `NO_COMPARISON`, the case where
      there is nothing to judge at all — means the evaluation itself cannot
      be trusted, so the claim is `UNSUPPORTED` regardless of what the
      numbers say. A broken evaluation proves nothing, in either direction.
    - The candidate **beat the baseline, and the difference is significant**:
      `SUPPORTED`, or `WEAKLY_SUPPORTED` if any other check still raised a
      warning — a significant result with an unresolved caution attached is
      not the same confidence as a clean one.
    - The candidate **beat the baseline, but not significantly** (or
      significance could not be computed at all): `UNSUPPORTED`. This is
      §35's own worked example — "p = 0.18... does not provide sufficient
      evidence" — read literally: an unproven positive is not evidence,
      it is a direction with no confidence behind it yet.
    - The candidate **did not beat the baseline, and that is significant**:
      `CONTRADICTED` — the evidence does not merely fail to support the
      claim, it actively disagrees with it.
    - The candidate **did not beat the baseline, and that is not
      significant**: `UNSUPPORTED` — inconclusive either way.
    """
    if any(finding.severity == "critical" for finding in findings):
        return "UNSUPPORTED"

    better = any(finding.code == "CANDIDATE_OUTPERFORMED_BASELINE" for finding in findings)
    significant = any(
        finding.code == "STATISTICALLY_SIGNIFICANT_DIFFERENCE" for finding in findings
    )
    has_warning = any(finding.severity == "warning" for finding in findings)

    if better:
        if not significant:
            return "UNSUPPORTED"
        return "WEAKLY_SUPPORTED" if has_warning else "SUPPORTED"
    return "CONTRADICTED" if significant else "UNSUPPORTED"
