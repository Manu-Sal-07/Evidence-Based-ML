"""The investigation graph.

`hld.md` §4.3's state diagram, compiled. Week 7 builds the arc from
`understand_problem` to the approval pause, plus the first step past it;
`collect_evidence` arrived in week 10 as one more node and one more edge on
this graph, not a second graph. Week 11 finishes the diagram the same way:
`skeptic`, `revise_plan` and `decide`, plus the one genuinely new shape in
this graph — a **loop**. `skeptic` routes to `revise_plan` when the verdict is
`UNSUPPORTED` or `CONTRADICTED` and the revision budget allows it, and
`revise_plan` always leads back to `await_approval`, so a revised candidate
gets the same human approval and the same `execute_plan` interrupt a first
proposal does. The loop is bounded by `MAX_REVISIONS`, checked here in the
routing function rather than inside `revise_plan` itself — see
`_route_after_skeptic`.

**The interrupt is the whole point of the week.** The graph is compiled with
`interrupt_before=["execute_plan"]`, which means: run every node up to that
boundary, write the checkpoint, and stop. Not block — *stop*. `invoke()`
returns, the process is free, and the run exists only as rows in Postgres
until someone resumes it.

Two things follow that are easy to get wrong:

- **Nothing after the interrupt may assume the same process.** Between the
  pause and the resume the worker can be redeployed, the machine can be
  replaced, and days can pass. That is why `state.py` carries only ids and why
  nodes re-fetch.
- **The `thread_id` is the investigation id.** LangGraph keys checkpoints by
  thread; using the investigation's own id means a resume needs no lookup
  table and no extra column to go wrong. `investigations.thread_id` exists in
  the schema and is written for readability, but the graph does not depend on
  it.

The framework lives here and in `nodes.py` and nowhere else. ADR-006: "the
domain never imports LangGraph, so the framework stays replaceable." An
import-linter contract enforces it.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.agents import nodes
from app.agents.metering import metered_node
from app.agents.state import InvestigationState
from app.domain.entities import NodeKind

if TYPE_CHECKING:
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph.state import CompiledStateGraph

    from app.agents.nodes import NodeContext

# The node the graph pauses before. Named once, used by the compile call and
# by the resume path, so the two cannot disagree about where the boundary is.
APPROVAL_INTERRUPT_NODE = "execute_plan"

# `hld.md` §4.3's LLM/DETERMINISTIC column, as data rather than docstrings.
# "LLM" means the node *can* reach a model, even if only for best-effort
# prose after its real output is final — `skeptic` and `decide` are LLM here
# for exactly that reason: their narration spends tokens, and a ledger that
# filed those tokens under a DETERMINISTIC label would be lying about where
# the model is. `agent_runs_deterministic_has_no_tokens` holds this table to
# account in the database: a DETERMINISTIC node that ever reaches a model
# fails its own row's insert rather than recording the call quietly.
NODE_KINDS: dict[str, NodeKind] = {
    "understand_problem": "DETERMINISTIC",
    "investigate_dataset": "DETERMINISTIC",
    "generate_plans": "LLM",
    "await_approval": "DETERMINISTIC",
    APPROVAL_INTERRUPT_NODE: "DETERMINISTIC",
    "collect_evidence": "DETERMINISTIC",
    "skeptic": "LLM",
    "revise_plan": "LLM",
    "decide": "LLM",
}


def build_graph(context: NodeContext, checkpointer: PostgresSaver) -> CompiledStateGraph:
    """Compile the graph against a checkpointer.

    `context` is bound into each node with `partial` rather than passed
    through state, because it holds a session factory and a planner — live
    objects that must never be serialized. Keeping them out of state is what
    `state.py`'s `extra="forbid"` enforces from the other side.
    """
    graph: StateGraph = StateGraph(InvestigationState)

    def add(name: str, fn: Callable[..., dict[str, object]]) -> None:
        # Every node is metered, deterministic ones included: "how long did
        # each step take" is half the question, and `execute_plan`'s sandbox
        # time is usually most of the answer.
        graph.add_node(
            name,
            metered_node(
                name, NODE_KINDS[name], partial(fn, context=context), context.record_agent_run
            ),
        )

    add("understand_problem", nodes.understand_problem)
    add("investigate_dataset", nodes.investigate_dataset)
    add("generate_plans", nodes.generate_plans)
    add("await_approval", nodes.await_approval)
    add(APPROVAL_INTERRUPT_NODE, nodes.execute_plan)
    add("collect_evidence", nodes.collect_evidence)
    add("skeptic", nodes.skeptic)
    add("revise_plan", nodes.revise_plan)
    add("decide", nodes.decide)

    graph.add_edge(START, "understand_problem")
    # Each step is guarded: a node that recorded an error routes to END rather
    # than to the next node. Without this the graph would carry a failure
    # forward and produce a second, confusing failure in a node that never had
    # valid inputs — and the checkpoint would name the wrong culprit.
    graph.add_conditional_edges(
        "understand_problem",
        _continue_unless_failed("investigate_dataset"),
        {"investigate_dataset": "investigate_dataset", END: END},
    )
    graph.add_conditional_edges(
        "investigate_dataset",
        _continue_unless_failed("generate_plans"),
        {"generate_plans": "generate_plans", END: END},
    )
    graph.add_conditional_edges(
        "generate_plans",
        _continue_unless_failed("await_approval"),
        {"await_approval": "await_approval", END: END},
    )
    # No condition here. `await_approval` is followed by the interrupt, and
    # the graph must reach that boundary to write the checkpoint the resume
    # depends on.
    graph.add_edge("await_approval", APPROVAL_INTERRUPT_NODE)
    # Guarded like the others, and the guard means something specific here: a
    # *failed experiment* is not a node error — week 9 records an OOM kill as
    # an experiment with an `exit_reason`, and evidence collection still runs
    # and still writes the leakage and profile rows. Only being unable to
    # reach the sandbox at all sets an error, and then there is nothing to
    # collect because nothing was attempted.
    graph.add_conditional_edges(
        APPROVAL_INTERRUPT_NODE,
        _continue_unless_failed("collect_evidence"),
        {"collect_evidence": "collect_evidence", END: END},
    )
    graph.add_conditional_edges(
        "collect_evidence",
        _continue_unless_failed("skeptic"),
        {"skeptic": "skeptic", END: END},
    )
    # The loop. `_route_after_skeptic` reads both the verdict and the
    # revision budget, so this is the one place a reader needs to look to
    # answer "when does this graph revise a plan, and when does it stop
    # trying?" — not spread across `skeptic`, `revise_plan` and a config file.
    graph.add_conditional_edges(
        "skeptic",
        _route_after_skeptic,
        {"decide": "decide", "revise_plan": "revise_plan", END: END},
    )
    # Guarded like every other LLM node: a `revise_plan` that failed (the
    # provider was unreachable, or the model answered badly twice) must not
    # proceed to `await_approval` with nothing new to approve.
    graph.add_conditional_edges(
        "revise_plan",
        _continue_unless_failed("await_approval"),
        {"await_approval": "await_approval", END: END},
    )
    # `decide` never records an error — a failed narration degrades to a
    # deterministic-only decision rather than failing the node (see its
    # docstring) — so this is the state diagram's own `decide --> [*]`,
    # unconditional.
    graph.add_edge("decide", END)

    return graph.compile(
        checkpointer=checkpointer,
        # Pause *before* execute_plan, not after await_approval. Equivalent
        # today, but they diverge the moment week 11's revise_plan adds a
        # second path into execution: naming the node that must not run
        # without approval keeps the guard attached to the thing being
        # guarded, rather than to one route that happens to reach it.
        interrupt_before=[APPROVAL_INTERRUPT_NODE],
    )


def thread_config(investigation_id: UUID) -> RunnableConfig:
    """The config that identifies one investigation's checkpoint thread.

    A function rather than an inline dict at three call sites: getting this
    key wrong resumes a *different* investigation, which is a bug that would
    look like data corruption rather than like a typo.
    """
    return RunnableConfig(configurable={"thread_id": str(investigation_id)})


def _continue_unless_failed(next_node: str) -> Callable[[InvestigationState], str]:
    """Route to `next_node`, or to END if the state carries an error."""

    def route(state: InvestigationState) -> str:
        return END if state.errors else next_node

    return route


def _route_after_skeptic(state: InvestigationState) -> str:
    """`skeptic --> decide` on a supported verdict; `--> revise_plan` on an
    unsupported one, bounded by `MAX_REVISIONS`; `--> END` on a node failure.

    The one place `hld.md` §4.3's `revisions < 2` guard is actually checked.
    `revise_plan` itself never asks this question — it is only ever invoked
    once this function has already answered it, which is what keeps the
    bound visible in one function rather than duplicated into every node
    that might need to enforce it.
    """
    if state.errors:
        return END
    if state.skeptic_verdict in ("SUPPORTED", "WEAKLY_SUPPORTED"):
        return "decide"
    if state.revision_count < nodes.MAX_REVISIONS:
        return "revise_plan"
    # Budget exhausted: still route to `decide`, not END. `hld.md`'s diagram
    # is explicit — `revise_plan --> decide : revision budget exhausted` —
    # because an investigation that tried twice and never found support is
    # not a failure of the *graph*; it is a real, reportable outcome, and
    # `decide` says so honestly rather than the run simply stopping.
    return "decide"
