"""Scoring the leakage detectors against a labelled suite.

This module is what converts "the detectors seem to work" into a number, and
it is the reason `00 scope and plan.md` §3.4 moved the evaluation suite to sit
beside leakage detection rather than at the end of the project.

The framing that matters: **a leakage detector is a classifier.** Each
`(finding code, column)` pair it emits is a prediction, and the labelled suite
says which pairs are correct. So the right vocabulary is precision and recall,
and the right instinct is the one from any other classification problem —
they trade off, and which one matters more depends on the cost of each error.

Here the costs are genuinely asymmetric and worth stating:

- A **false negative** is leakage that ships. A model gets deployed on a
  feature that will not exist at inference time, and the product failed at
  the one job it exists to do.
- A **false positive** is crying wolf. It is cheaper per incident, but it
  compounds: a tool that flags honest features trains its users to dismiss
  every finding, at which point the true positives stop working too.

So neither is free, which is why the suite is half clean datasets and why the
report prints both numbers per code rather than a single blended score. An F1
alone would hide exactly the trade-off we want visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.ml.profiling import Finding

# A prediction: which code fired on which column.
Prediction = tuple[str, str]


@dataclass(frozen=True)
class DetectorScore:
    """Precision and recall for one finding code."""

    code: str
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float:
        """Of what it flagged, how much was real.

        Defined as 1.0 when the detector flagged nothing: a detector that
        never fires has made no incorrect claims. That is not a loophole —
        its recall will be 0.0, and the two are always reported together for
        exactly this reason.
        """
        predicted = self.true_positives + self.false_positives
        return 1.0 if predicted == 0 else self.true_positives / predicted

    @property
    def recall(self) -> float:
        """Of what was really there, how much it found.

        Defined as 1.0 when there was nothing to find, for the mirror-image
        reason: a detector cannot be penalised for missing defects that the
        suite never planted.
        """
        actual = self.true_positives + self.false_negatives
        return 1.0 if actual == 0 else self.true_positives / actual

    @property
    def f1(self) -> float:
        precision, recall = self.precision, self.recall
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class EvaluationReport:
    per_code: dict[str, DetectorScore]
    # Cases where a detector fired on a dataset with no planted defect at
    # all. Tracked separately because a false positive on a *clean* dataset
    # is the one users notice and the one that erodes trust fastest.
    false_positives_on_clean: list[tuple[str, Prediction]]
    datasets_evaluated: int

    @property
    def overall(self) -> DetectorScore:
        return DetectorScore(
            code="ALL",
            true_positives=sum(s.true_positives for s in self.per_code.values()),
            false_positives=sum(s.false_positives for s in self.per_code.values()),
            false_negatives=sum(s.false_negatives for s in self.per_code.values()),
        )


def score(
    results: list[tuple[str, set[Prediction], set[Prediction]]],
) -> EvaluationReport:
    """Score `(dataset name, predicted, expected)` triples.

    Takes already-computed predictions rather than running the detectors
    itself, so this module stays free of pandas and of the detector registry
    — it is arithmetic over sets, and it is unit-testable by handing it
    literal sets with no dataset anywhere in sight.

    Scoring is **per code**, not globally. A single blended number would let
    a strong temporal detector hide a broken identifier detector, and the
    whole point of `detector_version` on a finding is to be able to say which
    specific detector got better or worse.
    """
    codes: set[str] = set()
    for _, predicted, expected in results:
        codes.update(code for code, _ in predicted)
        codes.update(code for code, _ in expected)

    counts: dict[str, list[int]] = {code: [0, 0, 0] for code in codes}
    clean_failures: list[tuple[str, Prediction]] = []

    for name, predicted, expected in results:
        for code in codes:
            predicted_for_code = {p for p in predicted if p[0] == code}
            expected_for_code = {e for e in expected if e[0] == code}
            counts[code][0] += len(predicted_for_code & expected_for_code)
            counts[code][1] += len(predicted_for_code - expected_for_code)
            counts[code][2] += len(expected_for_code - predicted_for_code)

        if not expected:
            clean_failures.extend((name, prediction) for prediction in sorted(predicted))

    return EvaluationReport(
        per_code={
            code: DetectorScore(
                code=code,
                true_positives=values[0],
                false_positives=values[1],
                false_negatives=values[2],
            )
            for code, values in sorted(counts.items())
        },
        false_positives_on_clean=clean_failures,
        datasets_evaluated=len(results),
    )


def predictions_from(findings: list[Finding]) -> set[Prediction]:
    """Reduce findings to the `(code, column)` pairs the suite labels.

    Confidence and severity are deliberately dropped. The suite's ground
    truth answers "is there leakage in this column", not "with what
    confidence" — inventing labelled confidences would mean asserting on a
    number nobody can independently verify, which is the kind of measurement
    that looks rigorous and is not.
    """
    return {(f.code, f.column_name or "") for f in findings}


def format_report(report: EvaluationReport) -> str:
    """A fixed-width table, for the README and for CI output."""
    lines = [
        f"Leakage detector evaluation — {report.datasets_evaluated} datasets",
        "",
        f"{'code':<32}{'precision':>11}{'recall':>9}{'f1':>7}{'TP':>5}{'FP':>5}{'FN':>5}",
        "-" * 74,
    ]
    for code, detector_score in report.per_code.items():
        lines.append(
            f"{code:<32}{detector_score.precision:>11.3f}{detector_score.recall:>9.3f}"
            f"{detector_score.f1:>7.3f}{detector_score.true_positives:>5}"
            f"{detector_score.false_positives:>5}{detector_score.false_negatives:>5}"
        )
    overall = report.overall
    lines.append("-" * 74)
    lines.append(
        f"{'ALL':<32}{overall.precision:>11.3f}{overall.recall:>9.3f}{overall.f1:>7.3f}"
        f"{overall.true_positives:>5}{overall.false_positives:>5}{overall.false_negatives:>5}"
    )

    if report.false_positives_on_clean:
        lines.append("")
        lines.append("False positives on clean datasets (the ones users notice):")
        for name, (code, column) in report.false_positives_on_clean:
            lines.append(f"  {name}: {code} on {column!r}")

    return "\n".join(lines)


def as_dict(report: EvaluationReport) -> dict[str, Any]:
    """Machine-readable form, for storing a run alongside a detector version."""
    return {
        "datasets_evaluated": report.datasets_evaluated,
        "per_code": {
            code: {
                "precision": round(s.precision, 6),
                "recall": round(s.recall, 6),
                "f1": round(s.f1, 6),
                "true_positives": s.true_positives,
                "false_positives": s.false_positives,
                "false_negatives": s.false_negatives,
            }
            for code, s in report.per_code.items()
        },
        "false_positives_on_clean": [
            {"dataset": name, "code": code, "column": column}
            for name, (code, column) in report.false_positives_on_clean
        ],
    }
