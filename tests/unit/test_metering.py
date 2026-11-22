"""`agents/metering.py`: every model call attributed to a step, however it ends.

The failure cases are the point. Before week 14 the only tokens that reached
the database were a successful planner's; the three tests marked "the gap"
below each pin one of the paths that used to lose them.

Prometheus assertions are deltas, for the reason `test_metrics.py` gives:
the counters are process-global.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.graph import NODE_KINDS, build_graph
from app.agents.metering import (
    MeteredLLM,
    agent_run_scope,
    metered,
    metered_node,
)
from app.agents.nodes import NodeContext
from app.agents.state import InvestigationState, NodeError
from app.domain.entities import AgentRun
from app.domain.llm import LLMError, LLMRequest, LLMUnavailableError, LLMUsage
from app.infrastructure.llm.stub import StubLLM
from app.infrastructure.metrics import LLM_REQUESTS_TOTAL, LLM_TOKENS_TOTAL

_REQUEST = LLMRequest(system="s", user="u", tier="standard")


def _sample(metric: Any, **labels: str) -> float:
    return float(metric.labels(**labels)._value.get())


def _scope(recorded: list[AgentRun], *, node: str = "generate_plans", kind: str = "LLM"):
    return agent_run_scope(
        investigation_id=uuid4(),
        node=node,
        kind=kind,  # type: ignore[arg-type]
        record=recorded.append,
    )


def test_every_call_inside_a_scope_is_summed_into_one_row() -> None:
    recorded: list[AgentRun] = []
    llm = MeteredLLM(StubLLM(["a", "b"]))

    with _scope(recorded):
        llm.complete(_REQUEST)
        llm.complete(_REQUEST)

    [run] = recorded
    assert (run.llm_calls, run.prompt_tokens, run.completion_tokens) == (2, 200, 400)
    assert run.model == "stub"
    assert run.status == "OK"


def test_the_gap_a_rejected_attempt_still_costs_what_it_cost() -> None:
    """The planner's reprompt path: two answers, both unusable, both paid for.
    The caller raises `PlannerRejectedError`, which carries no usage — so the
    only place this cost can be caught is the port."""
    recorded: list[AgentRun] = []
    llm = MeteredLLM(StubLLM(["garbage", "still garbage"]))

    with pytest.raises(ValueError), _scope(recorded):
        llm.complete(_REQUEST)
        llm.complete(_REQUEST)
        raise ValueError("the caller rejected both answers")

    [run] = recorded
    assert run.status == "ERROR"
    assert run.error == "ValueError"
    assert run.prompt_tokens + run.completion_tokens == 600


def test_the_gap_a_call_that_raised_is_counted_as_a_call_with_no_tokens() -> None:
    """ "The provider was down for both attempts" is two calls and zero
    tokens — a different fact from "no call was made"."""
    recorded: list[AgentRun] = []
    llm = MeteredLLM(StubLLM([LLMUnavailableError("down")]))

    with pytest.raises(LLMUnavailableError), _scope(recorded):
        llm.complete(_REQUEST)

    [run] = recorded
    assert run.llm_calls == 1
    assert run.prompt_tokens == 0


def test_the_gap_narration_usage_is_recorded_though_no_caller_reads_it() -> None:
    """`skeptic` and `decide` never read `response.usage`. They do not need
    to: the port read it on their behalf."""
    recorded: list[AgentRun] = []
    llm = MeteredLLM(StubLLM(["prose"]))

    with _scope(recorded, node="skeptic"):
        _ = llm.complete(_REQUEST).text

    assert recorded[0].prompt_tokens == 100


def test_the_meter_does_not_change_what_the_agent_sees() -> None:
    usage = LLMUsage(prompt_tokens=7, completion_tokens=3, model="m")
    inner = StubLLM(["exactly this"], usage=usage)
    response = MeteredLLM(inner).complete(_REQUEST)
    assert response.text == "exactly this"
    assert response.usage == usage
    assert inner.requests == [_REQUEST]


def test_a_call_outside_any_scope_still_works_and_is_still_counted() -> None:
    before = _sample(LLM_REQUESTS_TOTAL, tier="standard", outcome="ok")
    MeteredLLM(StubLLM(["x"])).complete(_REQUEST)
    assert _sample(LLM_REQUESTS_TOTAL, tier="standard", outcome="ok") == before + 1


def test_prometheus_counts_outcomes_and_tokens() -> None:
    llm = MeteredLLM(
        StubLLM(
            ["ok", LLMUnavailableError("down"), LLMError("bad")],
            usage=LLMUsage(prompt_tokens=11, completion_tokens=5, model="metrics-test-model"),
        )
    )
    before = {
        o: _sample(LLM_REQUESTS_TOTAL, tier="standard", outcome=o)
        for o in ("ok", "unavailable", "error")
    }
    prompt_before = _sample(LLM_TOKENS_TOTAL, model="metrics-test-model", kind="prompt")

    llm.complete(_REQUEST)
    with pytest.raises(LLMUnavailableError):
        llm.complete(_REQUEST)
    with pytest.raises(LLMError):
        llm.complete(_REQUEST)

    for outcome in ("ok", "unavailable", "error"):
        assert _sample(LLM_REQUESTS_TOTAL, tier="standard", outcome=outcome) == before[outcome] + 1
    assert (
        _sample(LLM_TOKENS_TOTAL, model="metrics-test-model", kind="prompt") == prompt_before + 11
    )


def test_no_llm_metric_carries_an_unbounded_label() -> None:
    """The cardinality rule `infrastructure/metrics.py` states: per-investigation
    cost is a row in `agent_runs`, never a label."""
    for metric in (LLM_REQUESTS_TOTAL, LLM_TOKENS_TOTAL):
        assert not {"investigation_id", "user_id", "node"} & set(metric._labelnames)


def test_wrapping_twice_does_not_count_twice() -> None:
    recorded: list[AgentRun] = []
    llm = metered(metered(StubLLM(["x"])))

    with _scope(recorded):
        llm.complete(_REQUEST)

    assert recorded[0].llm_calls == 1


def test_scopes_do_not_leak_into_the_next_step() -> None:
    """The worker runs every job on one thread; a scope that survived its
    block would bill the next job's tokens to this one."""
    first: list[AgentRun] = []
    second: list[AgentRun] = []
    llm = MeteredLLM(StubLLM(["a", "b"]))

    with _scope(first):
        llm.complete(_REQUEST)
    llm.complete(_REQUEST)  # between steps: no scope is open
    with _scope(second):
        pass

    assert first[0].llm_calls == 1
    assert second[0].llm_calls == 0


def test_a_recorder_failure_never_masks_the_steps_own_exception() -> None:
    """Raising from a `finally` would replace the exception that explains the
    failure with one about bookkeeping."""

    def broken_recorder(_run: AgentRun) -> None:
        raise RuntimeError("database is down")

    with (
        pytest.raises(KeyError),
        agent_run_scope(investigation_id=uuid4(), node="n", kind="LLM", record=broken_recorder),
    ):
        raise KeyError("the real problem")


def test_a_recorder_failure_on_a_healthy_step_is_loud() -> None:
    """Off the error path it propagates — that is how
    `agent_runs_deterministic_has_no_tokens` gets to fail loudly."""

    def rejecting_recorder(_run: AgentRun) -> None:
        raise RuntimeError("constraint violated")

    with (
        pytest.raises(RuntimeError, match="constraint"),
        agent_run_scope(
            investigation_id=uuid4(), node="n", kind="DETERMINISTIC", record=rejecting_recorder
        ),
    ):
        pass


def _state() -> InvestigationState:
    return InvestigationState(
        investigation_id=uuid4(),
        dataset_version_id=uuid4(),
        project_id=uuid4(),
        user_id=uuid4(),
        user_request="why",
    )


def test_a_node_that_records_its_own_error_is_failed_with_its_code() -> None:
    recorded: list[AgentRun] = []
    state = _state()

    def node(s: InvestigationState) -> dict[str, Any]:
        return s.with_error(NodeError(node="generate_plans", code="PLANNER_REJECTED", message="m"))

    metered_node("generate_plans", "LLM", node, recorded.append)(state)

    assert recorded[0].status == "FAILED"
    assert recorded[0].error == "PLANNER_REJECTED"


def test_a_node_carrying_an_earlier_error_is_not_blamed_for_it() -> None:
    """Only an error *added* by this node is this node's failure."""
    recorded: list[AgentRun] = []
    earlier = NodeError(node="understand_problem", code="OLD", message="m")
    state = _state().model_copy(update={"errors": [earlier]})

    metered_node("x", "DETERMINISTIC", lambda s: {"current_node": "x"}, recorded.append)(state)

    assert recorded[0].status == "OK"


def test_every_graph_node_has_a_declared_kind() -> None:
    """A node added to the graph without a row in `NODE_KINDS` would fail at
    compile time with a KeyError; this makes the reverse true as well, so
    the table cannot describe nodes the graph no longer has."""
    context = NodeContext(session_factory=lambda: None, plan_service_factory=lambda s: None)  # type: ignore[arg-type,return-value]
    compiled = build_graph(context, InMemorySaver())  # type: ignore[arg-type]
    assert set(compiled.nodes) - {"__start__"} == set(NODE_KINDS)
