"""The audit graph's state: plain, serializable models, nothing live.

Like the platform's investigation graph (ADR-006), state must survive a checkpoint round trip,
so it holds data and never a runner, an LLM client or an open file. Those are closed over by
`build_audit_graph`. The one large thing it carries is the trace (events and capture index);
the captured *objects* stay in the artifact directory and are only ever opened by the analysis
worker.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.audit.analysis.models import InterventionSpec, ReplayResult
from app.audit.inspect.hypothesis import Hypothesis
from app.audit.judge.verdict import AuditResult, Finding
from app.audit.llm.post_outcome import PostOutcomeSuspicion
from app.audit.reconstruct.plan import ReconstructionPlan
from app.audit.trace.model import PipelineTrace


class Candidate(BaseModel):
    """A proposed intervention and why. Proposals are cheap; only measurement confers status."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    columns: list[str] = Field(default_factory=list)
    summary: str


class AuditState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # --- inputs ---
    path: str
    repeats: int = 10
    interactive: bool = False
    use_llm: bool = False
    # --- stage outputs, filled in order ---
    trace: PipelineTrace | None = None
    plan: ReconstructionPlan | None = None
    replay: ReplayResult | None = None
    structural: list[Hypothesis] = Field(default_factory=list)
    #: What the LLM post-outcome-column node suspected, kept separately from `structural`
    #: because its text is model-written and must never be shown as deterministic.
    llm_column_suspicions: list[PostOutcomeSuspicion] = Field(default_factory=list)
    candidates: list[Candidate] = Field(default_factory=list)
    #: Entity columns the user confirmed (or None: use what was inferred).
    entity_columns: list[str] | None = None
    #: Columns a person confirmed were recorded after the outcome (verdict.NEEDS_HUMAN).
    post_outcome_columns: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    confirmed: list[InterventionSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    result: AuditResult | None = None
