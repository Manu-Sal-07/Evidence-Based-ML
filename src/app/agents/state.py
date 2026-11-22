"""The graph's state.

ADR-006 names two consequences of choosing LangGraph, and this module is the
first: **graph state must be fully serializable.** No DataFrames, no open file
handles, no client objects, no SQLAlchemy sessions. State holds IDs and
pointers; nodes re-fetch what they need.

That is not a framework quirk to work around — it is the property that makes
the pause possible at all. `hld.md` §4.4: the graph reaches the interrupt, the
checkpointer writes state to Postgres, and **the worker exits**. Minutes or
days later a different process, possibly a different deployment, loads that
row and continues. Anything in state that cannot survive a round trip through
JSON is something that cannot survive that gap.

Enforced rather than documented: this is a Pydantic model with
`extra="forbid"` and only primitive, UUID and small-structure fields, and
`test_state_is_json_serializable` round-trips it. A node that tries to stash a
DataFrame gets a validation error, not a mysterious failure at resume time
three weeks later.

**Why `dataset_version_id` and not the profile.** The profile is a large JSONB
document that already lives in Postgres, keyed by that id, and it is immutable
(week 4). Copying it into state would put a second copy in every checkpoint
row of every investigation — for data that cannot change and is one indexed
lookup away. IDs are the cheap, correct thing to serialize.
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# Where the graph stopped, from the graph's own point of view. Distinct from
# `investigations.status`, which is the *user-visible* lifecycle: the two are
# kept separate because the graph may retry a node several times without the
# user's view of the investigation changing at all.
NodeName = Literal[
    "understand_problem",
    "investigate_dataset",
    "generate_plans",
    "await_approval",
    "execute_plan",
    "collect_evidence",
    "skeptic",
    "revise_plan",
    "decide",
]


class NodeError(BaseModel):
    """A failure recorded in state rather than raised out of the graph.

    Some failures should stop the graph (a bug, a missing row). Others are
    outcomes the user needs to see and act on — the planner exhausting its
    retries, the provider being unreachable. Those are recorded here so the
    checkpoint carries *why* the run stopped, which is what makes a paused
    investigation explainable rather than merely stuck.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    node: str
    code: str
    message: str
    # Set when the failure is a provider outage rather than a bad answer.
    # ADR-010's degraded mode parks the investigation in NEEDS_LLM for this
    # case, and resumes cleanly later; a bad answer is not worth retrying.
    retryable: bool = False


class InvestigationState(BaseModel):
    """Everything the graph carries between nodes.

    Every field is either a scalar, a UUID, or a small JSON-safe structure.
    The largest thing here is `plan_version_ids` — a handful of UUIDs — and
    that is deliberate: a checkpoint is written on every super-step, so state
    size is multiplied by the number of steps in the run.
    """

    model_config = ConfigDict(extra="forbid")

    # --- set at start, never changed -----------------------------------------
    investigation_id: UUID
    dataset_version_id: UUID
    project_id: UUID
    # The user id is carried because nodes call application services that take
    # a `User` for authorization. The graph re-loads the user from this id
    # rather than carrying the entity, which would embed a password hash in
    # every checkpoint row.
    user_id: UUID
    user_request: str = Field(max_length=4000)

    # --- filled by understand_problem (LLM) ----------------------------------
    # Stored as a plain dict rather than a `ProblemSpec` so an older
    # checkpoint stays loadable if the spec gains a field. The graph revives
    # it through `validate_against_profile`, which is the same gate the LLM
    # output passed originally.
    problem_spec: dict[str, Any] | None = None

    # --- filled by investigate_dataset (deterministic) -----------------------
    # Column names only. The findings themselves are rows in
    # `dataset_findings`; duplicating their text into state would be a second
    # copy of data that is already durable and queryable.
    critical_leakage_columns: list[str] = Field(default_factory=list)
    warning_leakage_columns: list[str] = Field(default_factory=list)

    # --- filled by generate_plans (LLM) --------------------------------------
    plan_version_ids: list[UUID] = Field(default_factory=list)
    planner_attempts: int = 0
    planner_prompt_tokens: int = 0
    planner_completion_tokens: int = 0

    # --- filled by approval, before resume -----------------------------------
    approved_plan_version_id: UUID | None = None
    execution_id: UUID | None = None

    # --- filled by collect_evidence (deterministic) --------------------------
    # A count, not the ids. The evidence rows are durable, queryable and
    # already scoped to this investigation, so carrying their ids would put a
    # growing list into every checkpoint row for data one indexed lookup away
    # — the same reasoning that keeps the profile out of state. The count is
    # here because "the node ran and derived nothing" and "the node never ran"
    # are different states, and a resumed graph must be able to tell them
    # apart without a query.
    evidence_count: int = 0

    # --- filled by skeptic (deterministic checks, LLM narration) --------------
    # The one field the routing after `skeptic` reads. LangGraph's conditional
    # edges take only `state` — no context, no database — so the verdict has
    # to be here for the graph to route on it without a query. Everything
    # else about the report (the findings, the narrative) stays in
    # `skeptic_reports`, which is durable and already keyed by execution.
    skeptic_verdict: str | None = None

    # --- bookkeeping ----------------------------------------------------------
    current_node: NodeName = "understand_problem"
    # `revision_count` mirrors the column that carries a CHECK constraint.
    # State is a cache of it, never the authority: an agent loop bounded only
    # by a number in a serialized blob is bounded only until someone edits the
    # blob (data-model.md §3.3).
    revision_count: int = 0
    errors: list[NodeError] = Field(default_factory=list)

    def with_error(self, error: NodeError) -> dict[str, Any]:
        """Return the state delta recording a failure.

        Nodes return *deltas*, not whole states, so LangGraph can merge them.
        Returning a fresh list rather than appending in place keeps the node
        free of side effects on an object the framework also holds.
        """
        return {"errors": [*self.errors, error]}
