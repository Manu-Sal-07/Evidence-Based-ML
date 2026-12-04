"""What crosses the sandbox boundary, in both directions. Plain JSON.

The result is parsed by the parent from a file written by a process that has
just unpickled objects produced by untrusted code, so it is validated as hostile:
strict types, no extra fields, bounded size.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.audit.reconstruct.plan import ReconstructionPlan

#: The plan's fidelity bar: a replay further than this from the claimed score
#: means the reconstruction is not faithful, and structural interventions are
#: marked UNVERIFIABLE instead of guessed.
FIDELITY_TOLERANCE = 0.005
MAX_RESULT_BYTES = 1_000_000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReplayRequest(_Strict):
    plan: ReconstructionPlan
    tolerance: float = FIDELITY_TOLERANCE


class Coverage(_Strict):
    """How much of the pipeline was reconstructed. Always reported, so a
    reader can judge the evidence behind a verdict."""

    split_kind: Literal["holdout", "cv", "none"] = "none"
    pre_split_steps: list[str] = Field(default_factory=list)
    post_split_steps: list[str] = Field(default_factory=list)
    final_estimator: str | None = None
    metric: str | None = None
    #: Capture items the replay needed but could not load.
    missing_items: list[str] = Field(default_factory=list)


class ReplayResult(_Strict):
    status: Literal["reproduced", "diverged", "unverifiable"]
    replayed_score: float | None = None
    claimed_score: float | None = None
    abs_diff: float | None = None
    tolerance: float = FIDELITY_TOLERANCE
    reason: str | None = None
    coverage: Coverage = Field(default_factory=Coverage)

    @property
    def structural_interventions_allowed(self) -> bool:
        return self.status == "reproduced"
