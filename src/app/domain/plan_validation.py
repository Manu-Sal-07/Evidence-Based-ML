"""Deterministic validation of a proposed plan.

`hld.md`'s node table: `validate_plans` is a **deterministic** node that
"rejects incoherent plans", and the example it gives is the one that matters —
random K-Fold on a dataset with a time column, rejected with a reason.

This is the second of two validation layers, and the split is deliberate:

- `domain/plan_spec.py` checks what is answerable from the document alone
  (is the model on the allow-list, does the metric suit the task, is the
  target also listed as a feature). It runs during the Pydantic parse, so a
  malformed plan never becomes an object.
- **This module** checks the plan against *reality* — the dataset profile, the
  problem spec, and the leakage findings. Those need I/O to obtain, so they
  cannot be Pydantic validators without dragging a database into a schema.

The most important rule here is the last one. Week 5's detectors find leakage;
this is where a finding acquires teeth. A plan that uses a column carrying a
critical leakage finding is **rejected**, not warned about — because the entire
product exists to stop exactly that experiment from being run, and a warning
someone can click past is not a control.

Every issue is a structured object, never a string. The API renders them, the
LLM reprompt path feeds them back, and week 11's Skeptic will consume the same
shape — three consumers that would otherwise each parse prose.

**Why this lives in `domain/` and not `ml/`.** It computes nothing: no pandas,
no numpy, no arithmetic over a dataset. It is policy over two dictionaries —
rules about which plans this system is willing to run, which is a business
rule in the same sense a status transition is. `ml/` is for code that
processes data. Keeping the distinction means the whole planning path imports
no data-science stack at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from app.domain.model_registry import (
    CLASSIFICATION_ONLY_STRATEGIES,
    RANDOM_SPLIT_STRATEGIES,
    resolve_metric,
)
from app.domain.plan_spec import PlanSpec
from app.domain.problem_spec import ProblemSpec

VALIDATOR_VERSION = "1.0.0"

Severity = Literal["error", "warning"]

# Below this, the minority class is rare enough that accuracy stops being an
# honest headline number: a majority-class baseline scores 1 - p and looks
# like a result. Not a statistical constant — a product judgement, named here
# so it can be argued with rather than buried in a comparison.
_IMBALANCE_THRESHOLD = 0.35


@dataclass(frozen=True)
class PlanIssue:
    """One problem with a plan.

    `code` is stable and machine-readable so the API, the reprompt path and
    the tests all key off the same value; `message` is for humans. Splitting
    them is what stops a reworded error message from breaking a test or a
    client.
    """

    code: str
    severity: Severity
    message: str
    field: str | None = None
    detail: dict[str, Any] | None = None


@dataclass(frozen=True)
class PlanValidationResult:
    issues: tuple[PlanIssue, ...]
    validator_version: str = VALIDATOR_VERSION

    @property
    def errors(self) -> tuple[PlanIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[PlanIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    @property
    def is_valid(self) -> bool:
        """Warnings do not block. Errors do.

        The distinction is whether a human reviewer could reasonably approve
        the plan anyway. "Your primary metric is fragile under imbalance" is
        advice; "this plan trains on a column that leaks the target" is not.
        """
        return not self.errors


@dataclass(frozen=True)
class LeakageSummary:
    """The subset of week 5's findings this module needs.

    A narrow value object rather than the full `DatasetFinding` list, so
    a caller can construct one in a test without building findings, and so
    the validator never sees the database ids and timestamps it has no use
    for.
    """

    critical_columns: frozenset[str] = frozenset()
    warning_columns: frozenset[str] = frozenset()


def validate_plan(
    plan: PlanSpec,
    *,
    problem: ProblemSpec,
    profile: dict[str, Any],
    leakage: LeakageSummary | None = None,
) -> PlanValidationResult:
    """Check one plan against the problem, the data and the findings."""
    leakage = leakage or LeakageSummary()
    columns = {str(column["name"]): column for column in profile.get("columns", [])}

    issues: list[PlanIssue] = []
    issues += _check_agrees_with_problem(plan, problem)
    issues += _check_columns_exist(plan, columns)
    issues += _check_validation_strategy(plan, problem)
    issues += _check_metric_choice(plan, problem, columns)
    issues += _check_leakage(plan, leakage)
    return PlanValidationResult(issues=tuple(issues))


def validate_plan_set(
    plans: list[PlanSpec],
    *,
    problem: ProblemSpec,
    profile: dict[str, Any],
    leakage: LeakageSummary | None = None,
) -> tuple[PlanValidationResult, ...]:
    """Validate a proposed set, plus the rules that only apply to a set.

    `generate_plans` emits 2-3 plans, and some errors are properties of the
    group rather than of any member — most importantly the missing baseline.
    Checking plans only one at a time would let a set of three strong
    candidates pass with nothing to compare them against, which is how a
    result gets reported with no floor beneath it (CONTEXT.md §28).
    """
    results = [
        validate_plan(plan, problem=problem, profile=profile, leakage=leakage) for plan in plans
    ]

    if plans and not any(plan.is_baseline for plan in plans):
        missing = PlanIssue(
            code="PLAN_SET_HAS_NO_BASELINE",
            severity="error",
            message=(
                "no plan in this set is a baseline; a candidate's score means nothing "
                "without an honest floor to compare it against"
            ),
        )
        # Attached to the first plan rather than returned separately: the
        # caller renders per-plan issue lists, and a set-level error with
        # nowhere to appear is an error nobody reads.
        results[0] = PlanValidationResult(issues=(missing, *results[0].issues))

    return tuple(results)


# --- individual rules ---------------------------------------------------------


def _check_agrees_with_problem(plan: PlanSpec, problem: ProblemSpec) -> list[PlanIssue]:
    """The plan must describe the problem that was actually posed.

    An LLM asked to plan for churn can return a perfectly valid plan for a
    different target. The schema cannot catch it — both documents are
    well-formed — so it is caught here, against the spec the user approved.
    """
    issues: list[PlanIssue] = []
    if plan.target != problem.target:
        issues.append(
            PlanIssue(
                code="PLAN_TARGET_MISMATCH",
                severity="error",
                message="plan target does not match the problem spec",
                field="target",
                detail={"plan_target": plan.target, "problem_target": problem.target},
            )
        )
    if plan.task_type != problem.task_type:
        issues.append(
            PlanIssue(
                code="PLAN_TASK_MISMATCH",
                severity="error",
                message="plan task type does not match the problem spec",
                field="task_type",
                detail={"plan": plan.task_type, "problem": problem.task_type},
            )
        )
    return issues


def _check_columns_exist(plan: PlanSpec, columns: dict[str, Any]) -> list[PlanIssue]:
    """Every column the plan names must be in the dataset.

    A hallucinated feature name is the most likely single failure of the
    planner node, and it is completely deterministic to catch.
    """
    issues: list[PlanIssue] = []

    unknown_features = sorted(set(plan.feature_columns) - set(columns))
    if unknown_features:
        issues.append(
            PlanIssue(
                code="PLAN_UNKNOWN_FEATURE_COLUMN",
                severity="error",
                message="plan references feature columns that are not in the dataset",
                field="feature_columns",
                detail={"columns": unknown_features},
            )
        )

    for index, step in enumerate(plan.preprocessing):
        unknown = sorted(set(step.columns) - set(columns))
        if unknown:
            issues.append(
                PlanIssue(
                    code="PLAN_UNKNOWN_PREPROCESSING_COLUMN",
                    severity="error",
                    message=f"preprocessing step {index} references unknown columns",
                    field=f"preprocessing[{index}].columns",
                    detail={"kind": step.kind, "columns": unknown},
                )
            )

    empty = [name for name in plan.feature_columns if columns.get(name, {}).get("is_empty")]
    if empty:
        issues.append(
            PlanIssue(
                code="PLAN_USES_EMPTY_COLUMN",
                severity="error",
                message="plan uses columns that are entirely missing",
                field="feature_columns",
                detail={"columns": sorted(empty)},
            )
        )

    constant = [
        name
        for name in plan.feature_columns
        if columns.get(name, {}).get("is_constant") and not columns.get(name, {}).get("is_empty")
    ]
    if constant:
        # A warning, not an error: a constant column contributes nothing but
        # breaks nothing, and a reviewer may have reasons to keep the feature
        # set stable across runs.
        issues.append(
            PlanIssue(
                code="PLAN_USES_CONSTANT_COLUMN",
                severity="warning",
                message="plan uses constant columns, which carry no signal",
                field="feature_columns",
                detail={"columns": sorted(constant)},
            )
        )

    return issues


def _check_validation_strategy(plan: PlanSpec, problem: ProblemSpec) -> list[PlanIssue]:
    """The rule `hld.md` names explicitly, and the reason this node exists.

    If the problem has a time column, the data is temporal, and a random
    split trains on rows that came *after* the rows it scores itself on. The
    resulting number is inflated and unfalsifiable — it looks like a good
    model rather than like a broken evaluation, which is precisely the class
    of result this product exists to catch.
    """
    issues: list[PlanIssue] = []
    strategy = str(plan.validation.strategy)

    if problem.time_column is not None and strategy in RANDOM_SPLIT_STRATEGIES:
        issues.append(
            PlanIssue(
                code="PLAN_RANDOM_SPLIT_ON_TEMPORAL_DATA",
                severity="error",
                message=(
                    f"{strategy} shuffles rows across time, but this problem has a "
                    f"prediction cutoff ({problem.time_column}); use time_series_split"
                ),
                field="validation.strategy",
                detail={"strategy": strategy, "time_column": problem.time_column},
            )
        )

    if strategy in CLASSIFICATION_ONLY_STRATEGIES and not problem.is_classification:
        issues.append(
            PlanIssue(
                code="PLAN_STRATIFIED_SPLIT_ON_REGRESSION",
                severity="error",
                message="stratified splitting needs discrete classes to stratify on",
                field="validation.strategy",
                detail={"strategy": strategy, "task_type": problem.task_type},
            )
        )

    if (
        problem.time_column is None and strategy == "time_series_split"
        # The mirror image, and only a warning: ordering-aware splitting on
        # data with no declared cutoff is over-cautious rather than wrong, and
        # the row order may genuinely be meaningful.
    ):
        issues.append(
            PlanIssue(
                code="PLAN_TEMPORAL_SPLIT_WITHOUT_TIME_COLUMN",
                severity="warning",
                message=(
                    "time_series_split assumes row order is chronological, but the "
                    "problem spec declares no time column"
                ),
                field="validation.strategy",
            )
        )

    return issues


def _check_metric_choice(
    plan: PlanSpec, problem: ProblemSpec, columns: dict[str, Any]
) -> list[PlanIssue]:
    """Reject a primary metric that will oversell the result.

    The specific case worth blocking: accuracy on an imbalanced target. At a
    10% positive rate, predicting "no" for everyone scores 90% — the
    majority-class baseline wearing a result's clothes. This is the most
    common way a tabular ML result is reported dishonestly, and it is fully
    determinable from the profile before anything runs.
    """
    issues: list[PlanIssue] = []
    metric = resolve_metric(str(plan.primary_metric))

    if not problem.is_classification or metric.robust_to_imbalance:
        return issues

    balance = minority_class_share(columns.get(problem.target))
    if balance is not None and balance < _IMBALANCE_THRESHOLD:
        issues.append(
            PlanIssue(
                code="PLAN_FRAGILE_PRIMARY_METRIC",
                severity="error",
                message=(
                    f"{metric.key} is not a trustworthy primary metric at a "
                    f"{balance:.1%} minority class; prefer pr_auc or balanced_accuracy"
                ),
                field="primary_metric",
                detail={"metric": metric.key, "minority_class_share": round(balance, 6)},
            )
        )

    return issues


def _check_leakage(plan: PlanSpec, leakage: LeakageSummary) -> list[PlanIssue]:
    """Where a week-5 finding becomes a gate rather than a note.

    A critical leakage finding on a column means the column carries
    information that will not exist at prediction time. Training on it
    produces a number that cannot be reproduced in production, so the plan is
    **rejected** — not flagged. This is the single place where the whole
    product's thesis is enforced rather than merely reported, and making it a
    warning would turn the system into a dashboard.
    """
    issues: list[PlanIssue] = []
    features = set(plan.feature_columns)

    leaking = sorted(features & leakage.critical_columns)
    if leaking:
        issues.append(
            PlanIssue(
                code="PLAN_USES_LEAKING_COLUMN",
                severity="error",
                message=(
                    "plan uses columns with critical leakage findings; the resulting "
                    "score could not be reproduced at prediction time"
                ),
                field="feature_columns",
                detail={"columns": leaking},
            )
        )

    suspected = sorted(features & leakage.warning_columns)
    if suspected:
        # Warning, matching the finding's own severity. Week 5 is deliberate
        # about confidence, and escalating a warning-level finding into a hard
        # block here would discard that judgement one layer later.
        issues.append(
            PlanIssue(
                code="PLAN_USES_SUSPECTED_LEAKING_COLUMN",
                severity="warning",
                message="plan uses columns with suspected (non-critical) leakage findings",
                field="feature_columns",
                detail={"columns": suspected},
            )
        )

    return issues


def minority_class_share(target_column: dict[str, Any] | None) -> float | None:
    """Share of rows in the least frequent class, from the profile.

    Public since week 10: `domain/evidence.py` puts this number into the
    DATASET_PROFILE payload, and the alternative was a second implementation
    of "read `top_values`, refuse to guess" that could drift from this one.

    Read from `top_values`, which the profiler already computes and orders
    deterministically. Returns `None` when the profile cannot answer —
    a numeric-coded target has no `top_values` — because guessing would mean
    blocking a plan on a number nobody measured.
    """
    if not target_column:
        return None
    top_values = target_column.get("top_values")
    if not top_values:
        return None

    counts = [int(entry["count"]) for entry in top_values]
    total = sum(counts)
    if total <= 0 or len(counts) < 2:
        return None
    return min(counts) / total
