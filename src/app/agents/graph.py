"""The investigation graph.

`hld.md` §4.3's state diagram, compiled. Week 7 builds the arc from
`understand_problem` to the approval pause, plus the first step past it;
`collect_evidence`, `skeptic`, `decide` and `revise_plan` arrive in weeks 10
and 11, as edges added to this graph rather than as a different graph.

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
from app.agents.state import InvestigationState

if TYPE_CHECKING:
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.graph.state import CompiledStateGraph

    from app.agents.nodes import NodeContext

# The node the graph pauses before. Named once, used by the compile call and
# by the resume path, so the two cannot disagree about where the boundary is.
APPROVAL_INTERRUPT_NODE = "execute_plan"


def build_graph(context: NodeContext, checkpointer: PostgresSaver) -> CompiledStateGraph:
    """Compile the graph against a checkpointer.

    `context` is bound into each node with `partial` rather than passed
    through state, because it holds a session factory and a planner — live
    objects that must never be serialized. Keeping them out of state is what
    `state.py`'s `extra="forbid"` enforces from the other side.
    """
    graph: StateGraph = StateGraph(InvestigationState)

    graph.add_node("understand_problem", partial(nodes.understand_problem, context=context))
    graph.add_node("investigate_dataset", partial(nodes.investigate_dataset, context=context))
    graph.add_node("generate_plans", partial(nodes.generate_plans, context=context))
    graph.add_node("await_approval", partial(nodes.await_approval, context=context))
    graph.add_node(APPROVAL_INTERRUPT_NODE, partial(nodes.execute_plan, context=context))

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
    graph.add_edge(APPROVAL_INTERRUPT_NODE, END)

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
