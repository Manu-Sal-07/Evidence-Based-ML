"""Leakage detection.

The differentiator, and the one feature where "it looks about right" is
worthless — which is why `ml/evaluation.py` and the labelled suite ship in the
same week. `00 scope and plan.md` §3.4: leakage detection is a classifier with
precision and recall, and without a labelled suite every subsequent change is
a guess.

**Runs after profiling, never with it.** `hld.md` §124 calls conflating the
two a common design mistake: profiling is target-agnostic and runs on upload,
leakage detection needs a `ProblemSpec` and runs once the problem is known.
Everything here takes a spec; nothing in `ml/profiling.py` does.

**Confidence, not certainty.** CONTEXT.md §27 is explicit that the system must
say "potential leakage, confidence 0.82" rather than "definitely leakage",
*unless deterministic evidence exists*. That distinction is encoded here
rather than left to prose: `LEAKAGE_TEMPORAL` compares two dates and either
finds rows from the future or does not, so it reports confidence 1.0. Every
association-based detector is a heuristic and scores below that, because a
feature can be legitimately very predictive.

**Registry, not a chain of ifs.** Each detector is a small class with one
method, and `run_detectors` iterates a list. Adding a detector must not mean
editing the runner — the same Open/Closed shape week 11's Skeptic check
registry uses, kept deliberately consistent so the two read the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Protocol

import numpy as np
import pandas as pd

from app.domain.problem_spec import ProblemSpec
from app.ml.association import Association, measure_association
from app.ml.columns import as_datetime
from app.ml.profiling import Finding

# Bumped whenever a detector's output changes for unchanged input. Stored on
# every finding, which is what lets the evaluation harness compare precision
# and recall *across versions* on the same labelled suite — without it, a
# re-run overwrites the history you would need to tell whether a change
# helped.
DETECTOR_VERSION = "1.0.0"


# --- thresholds ---------------------------------------------------------------
# Every one of these is measured against the labelled suite rather than chosen
# by taste. `scripts/evaluate_leakage_detectors.py` prints precision and recall
# per code, and `tests/unit/test_leakage_evaluation.py` gates on them.

# A re-encoded target. Measured, not guessed: an exact re-encoding scores
# 1.00 and one carrying 3% label noise scores 0.78, while the strongest
# *legitimate* feature in the suite reaches 0.50. An initial 0.90 missed the
# noisy case entirely — and real-world re-encodings are noisy, which is
# precisely the case worth catching.
_TARGET_DUPLICATE_MI = 0.70

# The catch-all. Deliberately the weakest signal here, and the suite says so
# out loud: the leaky feature in `high_association_feature` scores 0.36 while
# the honest one in `clean_strong_legitimate_feature` scores 0.50. **Mutual
# information alone cannot separate those two**, and no threshold exists that
# catches the first without flagging the second.
#
# That is a real limit, not a tuning failure, so it is handled by lowering the
# claim rather than by moving the number: this detector reports `info`
# severity with capped confidence, and the evaluation report carries its
# measured precision instead of hiding it inside a blended score. The sharp
# detectors — temporal especially — carry the weight.
_HIGH_ASSOCIATION_MI = 0.30

# Identifiers are judged against the estimator's own noise floor rather than
# a fixed number, because the right threshold depends on bin count and row
# count (see `_estimator_bias`). An ID has no causal relationship with
# anything, so the question is not "is this association large" but "is it
# larger than chance would produce".
#
# 2.5 is the midpoint of a measured gap, not a guess. Across the suite the
# innocent identifiers — one in every dataset — score between 0.41x and 1.96x
# their floor, the strong planted cohort scores 20.6x, and the deliberately
# weak one scores 2.97x. Anything in (1.96, 2.97) separates them; 2.5 leaves
# margin on both sides.
#
# The weak case exists because the first version of this detector, at 3.0,
# missed the real week-0 churn dataset by a hair (2.97 against 3.0) — and the
# suite could not tell, because every identifier case in it was far from the
# boundary. A suite with no case near a threshold cannot choose that
# threshold.
_IDENTIFIER_NOISE_MULTIPLE = 2.5


@dataclass(frozen=True)
class LeakageContext:
    """Everything a detector is allowed to see.

    Bundled into one object so a detector's signature never changes when a
    new input is needed — the registry keeps working and only the detectors
    that care read the new field. It carries the profile as well as the frame
    because several detectors need week 4's structural conclusions
    (`identifier_rate`, `semantic_type`) and recomputing them here would let
    the two disagree.
    """

    frame: pd.DataFrame
    profile: dict[str, Any]
    spec: ProblemSpec
    # Findings from detectors that already ran. Lets a general detector stand
    # down on a column a sharper one has already explained — see
    # `HighAssociationDetector`. Empty by default so a detector can still be
    # unit-tested in isolation.
    prior_findings: tuple[Finding, ...] = ()

    def already_explained(self, column: str) -> bool:
        return any(f.column_name == column for f in self.prior_findings)

    @property
    def target_values(self) -> pd.Series[Any]:
        return self.frame[self.spec.target]

    @property
    def feature_names(self) -> list[str]:
        """Every column except the target.

        The target is excluded here, once, rather than in each detector —
        a detector that forgot would report the target as leaking into
        itself with confidence 1.0, which is the most embarrassing possible
        false positive.
        """
        return [str(name) for name in self.frame.columns if str(name) != self.spec.target]

    def column_profile(self, name: str) -> dict[str, Any]:
        return next(c for c in self.profile["columns"] if str(c["name"]) == name)


class LeakageDetector(Protocol):
    """One detector. `code` is what it emits; `run` does the work."""

    code: str

    def run(self, context: LeakageContext) -> list[Finding]: ...


# --- the detectors ------------------------------------------------------------


class TemporalLeakageDetector:
    """Dates that postdate the prediction cutoff.

    **The only detector here with deterministic evidence**, and therefore the
    only one reporting confidence 1.0. The rule needs no statistics: given a
    cutoff column, any other date column holding a value *later* than the
    cutoff on the same row is information that could not have been known at
    prediction time. Either such rows exist or they do not.

    This is the planted defect in the week-0 churn dataset — for churned
    customers `last_activity_date` is drawn 5-45 days after `churn_date` —
    and the finding code `data-model.md` §3.2 names explicitly.
    """

    code = "LEAKAGE_TEMPORAL"

    def run(self, context: LeakageContext) -> list[Finding]:
        if context.spec.time_column is None:
            # No cutoff means "information from the future" has no definition
            # to test against. Reporting nothing is correct; guessing a cutoff
            # would produce confident findings from an invented premise.
            return []

        cutoff = as_datetime(context.frame[context.spec.time_column])
        if cutoff is None:
            return []

        findings: list[Finding] = []
        for name in context.feature_names:
            if name == context.spec.time_column:
                continue
            candidate = as_datetime(context.frame[name])
            if candidate is None:
                continue

            # Pairwise: only rows where both dates are present can violate.
            # A row missing either one is not evidence of anything, and
            # counting it would make the rate depend on missingness.
            comparable = candidate.notna() & cutoff.notna()
            if not comparable.any():
                continue

            violations = int((candidate[comparable] > cutoff[comparable]).sum())
            if violations == 0:
                continue

            findings.append(
                _finding(
                    self.code,
                    "critical",
                    column_name=name,
                    confidence=1.0,
                    detail={
                        "cutoff_column": context.spec.time_column,
                        "rows_after_cutoff": violations,
                        "rows_compared": int(comparable.sum()),
                        "violation_rate": round(violations / int(comparable.sum()), 6),
                    },
                )
            )
        return findings


class TargetDuplicateDetector:
    """A feature that restates the target.

    CONTEXT.md §27's first example: target `churn`, feature `churn_status`.
    Detected by association rather than by name, because the re-encoding is
    the point — the column is a different dtype with different values and a
    different name, and only its *information content* gives it away.
    """

    code = "LEAKAGE_TARGET_DUPLICATE"

    def run(self, context: LeakageContext) -> list[Finding]:
        findings: list[Finding] = []
        for name, association in _association_scores(context).items():
            if association.score < _TARGET_DUPLICATE_MI:
                continue
            findings.append(
                _finding(
                    self.code,
                    "critical",
                    column_name=name,
                    # Deliberately capped below 1.0 no matter how high the
                    # score. This is an inference from a statistic, not a
                    # proof — a feature genuinely can be near-perfectly
                    # predictive — and only the temporal detector has
                    # evidence strong enough to claim certainty.
                    confidence=round(min(association.score, 0.99), 2),
                    detail={
                        "normalised_mutual_information": round(association.score, 6),
                        "threshold": _TARGET_DUPLICATE_MI,
                        "target": context.spec.target,
                    },
                )
            )
        return findings


class IdentifierLeakageDetector:
    """An identifier that predicts the target.

    CONTEXT.md §27: "sometimes identifiers indirectly encode the target". An
    ID has no causal relationship with anything, so association between one
    and the target is an artefact of how rows were collected — an
    auto-incrementing key correlating with churn means an early cohort
    behaved differently, and a model trained on it learns the collection
    process rather than the phenomenon.

    Builds on week 4's structural conclusion rather than re-deriving it: the
    candidates are exactly the columns the profile already marked as
    identifier-like.
    """

    code = "LEAKAGE_IDENTIFIER"

    def run(self, context: LeakageContext) -> list[Finding]:
        scores = _association_scores(context, include_identifiers=True)
        findings: list[Finding] = []

        for name in context.feature_names:
            column = context.column_profile(name)
            if float(column.get("identifier_rate", 0.0)) < 0.99:
                continue
            association = scores.get(name)
            if association is None:
                continue
            # The threshold is relative to this column's own noise floor, not
            # an absolute score. An identifier that scores 0.067 where chance
            # alone would produce 0.004 is carrying real information it has
            # no business carrying; the same 0.067 on a tiny dataset with
            # many bins would be indistinguishable from noise.
            floor = association.noise_floor * _IDENTIFIER_NOISE_MULTIPLE
            if association.score <= floor:
                continue
            findings.append(
                _finding(
                    self.code,
                    "warning",
                    column_name=name,
                    # Lower ceiling than the other detectors: identifier
                    # association is the weakest evidence of the three, and
                    # the honest confidence reflects that rather than
                    # borrowing authority from a high MI score.
                    confidence=round(min(0.5 + association.score, 0.85), 2),
                    detail={
                        "normalised_mutual_information": round(association.score, 6),
                        "noise_floor": round(association.noise_floor, 6),
                        "identifier_rate": float(column["identifier_rate"]),
                        "noise_multiple": _IDENTIFIER_NOISE_MULTIPLE,
                    },
                )
            )
        return findings


class HighAssociationDetector:
    """A feature that is suspiciously predictive without restating the target.

    The catch-all for "too good to be true" — leakage that is neither a
    re-encoding nor a date, such as a field populated by the same process
    that produced the label. Deliberately the weakest signal here, and it
    stays out of the way of the sharper detectors: a column already reported
    as a target duplicate is not reported again at lower confidence, because
    two findings for one cause is noise that makes a findings panel worse.
    """

    code = "LEAKAGE_HIGH_ASSOCIATION"

    def run(self, context: LeakageContext) -> list[Finding]:
        findings: list[Finding] = []
        for name, association in _association_scores(context).items():
            if not (_HIGH_ASSOCIATION_MI <= association.score < _TARGET_DUPLICATE_MI):
                continue
            # Stand down where a sharper detector already explained this
            # column. Without this, a date column caught by the temporal
            # detector is reported a second time here as "suspiciously
            # predictive" — which is true, and useless: the cause is already
            # named, and two findings for one defect make a findings panel
            # worse rather than more thorough.
            if context.already_explained(name):
                continue
            findings.append(
                _finding(
                    self.code,
                    # `info`, not `warning`. The suite measures this detector
                    # as the low-precision one, and a severity that overstates
                    # its reliability is how users learn to ignore findings.
                    "info",
                    column_name=name,
                    confidence=round(min(association.score, 0.6), 2),
                    detail={
                        "normalised_mutual_information": round(association.score, 6),
                        "threshold": _HIGH_ASSOCIATION_MI,
                        "target": context.spec.target,
                        "advisory": True,
                    },
                )
            )
        return findings


# **Order is significant.** Each detector sees the findings of those before
# it, so the sharp, evidence-backed detectors run first and the advisory
# catch-all runs last, where it can stand down on columns already explained.
DEFAULT_DETECTORS: tuple[LeakageDetector, ...] = (
    TemporalLeakageDetector(),
    TargetDuplicateDetector(),
    IdentifierLeakageDetector(),
    HighAssociationDetector(),
)


def run_detectors(
    context: LeakageContext, detectors: tuple[LeakageDetector, ...] = DEFAULT_DETECTORS
) -> list[Finding]:
    """Run every detector and return their findings, sorted deterministically.

    A detector that raises is **not** caught here. A silent failure would
    show up as "no leakage found", which is the single most dangerous wrong
    answer this system can give — the caller sees a clean bill of health
    produced by a crash. The application layer decides what to do with the
    exception; the job fails loudly.
    """
    findings: list[Finding] = []
    for detector in detectors:
        # Each detector sees what the previous ones found. The ordering in
        # DEFAULT_DETECTORS therefore carries meaning — sharp, evidence-backed
        # detectors first, the advisory catch-all last — and that is stated
        # there rather than left for a reader to infer.
        findings.extend(detector.run(replace(context, prior_findings=tuple(findings))))
    # Same reasoning as the profiler: an explicit total order, so the output
    # is a function of the data rather than of iteration order.
    findings.sort(key=lambda f: (f.code, f.column_name or ""))
    return findings


# --- shared computation -------------------------------------------------------


def _association_scores(
    context: LeakageContext, *, include_identifiers: bool = False
) -> dict[str, Association]:
    """Normalised mutual information between every feature and the target.

    Identifier-like columns are excluded by default. A column with one
    distinct value per row has maximal mutual information with *any* target
    by construction, so including them would make every dataset with a
    primary key look like it leaks — the counting artefact described in
    `ml/association.py`. `IdentifierLeakageDetector` opts back in, because
    for that detector the artefact is the subject.
    """
    target = context.target_values
    scores: dict[str, Association] = {}

    for name in context.feature_names:
        column = context.column_profile(name)
        if not include_identifiers and float(column.get("identifier_rate", 0.0)) >= 0.99:
            continue
        if column["is_constant"] or column["is_empty"]:
            # No information to share, and `qcut` on a constant column is a
            # degenerate case rather than a meaningful zero.
            continue
        scores[name] = measure_association(context.frame[name], target)

    return scores


def _finding(
    code: str,
    severity: str,
    *,
    column_name: str,
    confidence: float,
    detail: dict[str, Any],
) -> Finding:
    return Finding(
        code=code,
        severity=severity,  # type: ignore[arg-type]  # callers pass literals
        detector="leakage",
        detector_version=DETECTOR_VERSION,
        column_name=column_name,
        confidence=confidence,
        detail=_json_safe(detail),
    )


def _json_safe(detail: dict[str, Any]) -> dict[str, Any]:
    """Coerce numpy scalars to Python types before they reach JSONB.

    `np.int64` and `np.float64` are not JSON-serialisable, and pandas returns
    them from almost every aggregation. Converting here, at the one place
    every detail dict passes through, is cheaper than remembering to cast at
    each of two dozen call sites — and a missed cast would fail at the
    database, a long way from the detector that caused it.
    """
    return {
        key: (value.item() if isinstance(value, np.generic) else value)
        for key, value in detail.items()
    }
