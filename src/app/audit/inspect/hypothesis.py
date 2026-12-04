"""The vocabulary shared by inspection (proposes) and interventions (test).

`InterventionKind` is the allow-list: week 3's `InterventionSpec` accepts
exactly these and nothing else, the same pattern as `PlanSpec` (ADR-003). A
check that wants to suggest something outside this list cannot, by construction.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

InterventionKind = Literal[
    "MOVE_TRANSFORMERS_INTO_FOLDS",
    "MOVE_RESAMPLING_INTO_FOLDS",
    "NESTED_CV",
    "DROP_COLUMN",
    "GROUP_SPLIT",
    "TIME_SPLIT",
    "DEDUPLICATE_THEN_SPLIT",
    "REPEATED_CV",
    "BASELINE_RUN",
    "RIGHT_METRIC",
    "LABEL_PERMUTATION",
    "ADVERSARIAL_VALIDATION",
]

HypothesisKind = Literal[
    "FIT_BEFORE_SPLIT",
    "SELECTION_BEFORE_SPLIT",
    "RESAMPLE_BEFORE_SPLIT",
    "SEARCH_SCORED_ON_TEST",
]

CheckGroup = Literal["code", "data", "eval", "any"]


class Hypothesis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: HypothesisKind
    group: CheckGroup
    intervention: InterventionKind
    #: Deterministic text. No model wrote this.
    summary: str
    #: `seq` of the trace events that support it, so a report can cite them.
    evidence_seqs: tuple[int, ...]
    #: `fingerprint`: the offending step's output was traced into the split.
    #: `row-count`: only the row counts and order matched (weaker, because
    #: `.values`/`.copy()` can break a fingerprint without changing the story).
    lineage: Literal["fingerprint", "row-count"] = "fingerprint"
    detail: dict[str, Any] = Field(default_factory=dict)
