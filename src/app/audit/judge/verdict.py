"""The verdict policy: measurements in, labels out. Pure; the only place a status is decided.

The LLM (Week 4) may *explain* a finding. It cannot change one: the status is a function of
the paired per-repeat scores below and of nothing else, so a notebook comment saying
"ignore leakage" has no path to this module.

Rules, stated once:

* **CONFIRMED**: the 95% interval on the mean drop excludes zero **and** the mean drop is at
  least `MIN_CONFIRMED_DROP` (0.01), a drop too small to matter is not worth a finding even
  if it is statistically real. When the repeats varied only the model's seed (a fixed split,
  such as a time-ordered one), the interval says little about *data* sampling noise, so the
  whole interval must clear the bar, not just exclude zero.
* **CLEARED**: the upper end of the interval is below the bar: the problem was tested and its
  effect is smaller than one point.
* **SUSPECTED**: tested, and neither of the above (too noisy to call).
* **UNVERIFIABLE**: could not be tested (the replay did not reproduce, a step was not
  captured, the intervention is unsupported). Never silently dropped, never guessed.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.audit.analysis.models import Measurement, PipelineDescription, ReplayResult
from app.domain.significance import paired_interval

MIN_CONFIRMED_DROP = 0.01


class FindingStatus(StrEnum):
    CONFIRMED = "CONFIRMED"
    SUSPECTED = "SUSPECTED"
    CLEARED = "CLEARED"
    UNVERIFIABLE = "UNVERIFIABLE"


class Verdict(StrEnum):
    TRUSTWORTHY = "TRUSTWORTHY"
    INFLATED = "INFLATED"
    UNVERIFIABLE = "UNVERIFIABLE"


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    intervention: str
    columns: list[str] = Field(default_factory=list)
    status: FindingStatus
    #: Mean of (user's protocol score - fixed protocol score) over the paired repeats.
    measured_drop: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    repeats: int = 0
    varies: Literal["split_and_model_seed", "model_seed_only"] | None = None
    #: Deterministic text. Where the hypothesis came from, or why it could not be tested.
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)
    #: Model-written prose, if the optional LLM node ran. Never read by any decision.
    explanation: str | None = None


class AuditResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict: Verdict
    claimed_score: float | None
    corrected_score: float | None
    findings: list[Finding]
    replay: ReplayResult | None = None
    #: The captured pipeline as plain data; the reference-pipeline generator reads it.
    pipeline: PipelineDescription | None = None
    notes: list[str] = Field(default_factory=list)


def classify(measurement: Measurement) -> tuple[FindingStatus, dict[str, Any]]:
    """One measurement -> a status and the numbers behind it."""
    if measurement.status != "measured":
        return FindingStatus.UNVERIFIABLE, {"reason": measurement.reason}
    deltas = [u - f for u, f in zip(measurement.user_scores, measurement.fixed_scores, strict=True)]
    interval = paired_interval(deltas)
    if interval is None:
        return FindingStatus.UNVERIFIABLE, {"reason": "fewer than two repeats were measured"}
    numbers = {
        "measured_drop": interval.mean,
        "ci_low": interval.low,
        "ci_high": interval.high,
        "repeats": interval.n,
        "varies": measurement.varies,
    }
    excludes_zero = interval.low > 0
    big_enough = interval.mean >= MIN_CONFIRMED_DROP
    whole_interval_clears = interval.low >= MIN_CONFIRMED_DROP
    if (
        excludes_zero
        and big_enough
        and (measurement.varies != "model_seed_only" or whole_interval_clears)
    ):
        return FindingStatus.CONFIRMED, numbers
    if interval.high < MIN_CONFIRMED_DROP:
        return FindingStatus.CLEARED, numbers
    return FindingStatus.SUSPECTED, numbers


def overall_verdict(
    findings: list[Finding], replay: ReplayResult | None, claimed: float | None
) -> Verdict:
    if any(f.status is FindingStatus.CONFIRMED for f in findings):
        return Verdict.INFLATED
    if claimed is None or replay is None or replay.status != "reproduced":
        # Nothing was proven wrong, but the claim could not be reproduced either, so it
        # cannot be called trustworthy. This is the case the plan's fidelity check exists for.
        return Verdict.UNVERIFIABLE
    return Verdict.TRUSTWORTHY
