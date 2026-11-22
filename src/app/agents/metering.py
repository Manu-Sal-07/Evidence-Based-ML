"""What every step cost: the metered LLM port and the per-node run scope.

`01 roadmap.md` §5, and ADR-010's "usage recorded per node in `agent_runs`",
which was stated in week 6 and never built.

**Why the port, and not the callers.** Before this module, token usage
reached the database on one path only — a planner that succeeded. A planner
that failed twice raised `PlannerRejectedError`, which carries no usage; the
Skeptic's narration and the Decision's narration never read `response.usage`
at all. The calls that went wrong were precisely the ones nobody could cost.
Threading usage back through every return type and every error type would
fix today's three gaps and leave the fourth to whoever adds the next call
site. Metering at the port — the one boundary every model call must cross —
means a new call site is counted without anyone remembering to count it.

**How a call finds its row.** `MeteredLLM` cannot know which node called it:
a `Planner` is built once per process and shared by every node. So the node
wrapper opens a *run scope* in a contextvar, and the metered port adds each
call's usage to whatever scope is open. The same pattern as
`infrastructure.logging.correlation_scope`, with the same `finally`
discipline, for the same reason: the worker runs every job on one thread,
and a scope that leaked would attribute the next job's tokens to this one.

A call made with no scope open is still counted in Prometheus, and logged as
a warning — it is a hole in the ledger, and a hole should be visible.

**The row is written in its own transaction.** A node that raised has had
its own transaction rolled back, but the tokens it spent were spent. Writing
the row alongside the node's work would erase the cost of exactly the runs
that failed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from app.agents.state import InvestigationState
from app.domain.entities import AgentRun, AgentRunStatus, NodeKind
from app.domain.ids import new_id
from app.domain.llm import LLMError, LLMPort, LLMRequest, LLMResponse, LLMUnavailableError
from app.infrastructure.logging import current_correlation_id, get_logger
from app.infrastructure.metrics import (
    LLM_REQUEST_DURATION_SECONDS,
    LLM_REQUESTS_TOTAL,
    LLM_TOKENS_TOTAL,
)

_log = get_logger("app.agents.metering")

RecordAgentRun = Callable[[AgentRun], None]


class GraphNode(Protocol):
    """A node as LangGraph types one. A Protocol rather than a `Callable`,
    because LangGraph's own protocol names the parameter `state` and a bare
    `Callable[[X], Y]` is positional-only, which does not match it."""

    def __call__(self, state: InvestigationState) -> dict[str, Any]: ...


@dataclass
class _Meter:
    """Mutable, and private to one scope. Never shared across scopes."""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str | None = None


_current_meter: ContextVar[_Meter | None] = ContextVar("agent_run_meter", default=None)


class MeteredLLM:
    """An `LLMPort` decorator: same interface, plus a ledger entry per call.

    Structurally an `LLMPort`, like every adapter. It changes no behaviour —
    not the request, not the response, not the exception — so wrapping or
    unwrapping it can never alter what an agent decides.
    """

    def __init__(self, inner: LLMPort) -> None:
        self._inner = inner

    def complete(self, request: LLMRequest) -> LLMResponse:
        meter = _current_meter.get()
        if meter is None:
            _log.warning("llm.call_outside_run_scope", tier=request.tier)
        else:
            # Counted before the call, so a call that raises is still a call:
            # "the provider was down for both attempts" is `llm_calls = 2` with
            # zero tokens, which is a different fact from "no call was made".
            meter.llm_calls += 1

        started = time.perf_counter()
        outcome = "ok"
        try:
            response = self._inner.complete(request)
        except LLMUnavailableError:
            outcome = "unavailable"
            raise
        except LLMError:
            outcome = "error"
            raise
        finally:
            LLM_REQUESTS_TOTAL.labels(tier=request.tier, outcome=outcome).inc()
            LLM_REQUEST_DURATION_SECONDS.labels(tier=request.tier).observe(
                time.perf_counter() - started
            )

        usage = response.usage
        if meter is not None:
            meter.prompt_tokens += usage.prompt_tokens
            meter.completion_tokens += usage.completion_tokens
            meter.model = usage.model or meter.model
        model = usage.model or "unknown"
        LLM_TOKENS_TOTAL.labels(model=model, kind="prompt").inc(usage.prompt_tokens)
        LLM_TOKENS_TOTAL.labels(model=model, kind="completion").inc(usage.completion_tokens)
        return response


def metered(llm: LLMPort) -> LLMPort:
    """Wrap once. Idempotent, because wrapping twice would count every token twice."""
    return llm if isinstance(llm, MeteredLLM) else MeteredLLM(llm)


class RunScope:
    """The handle a caller holds inside `agent_run_scope`.

    Only the outcome is settable. Tokens come from the metered port and time
    from the clock — nothing a caller says can change what was spent.
    """

    def __init__(self) -> None:
        self.status: AgentRunStatus = "OK"
        self.error: str | None = None

    def failed(self, code: str) -> None:
        """The step handled its own failure: recorded, not raised."""
        self.status = "FAILED"
        self.error = code


@contextmanager
def agent_run_scope(
    *,
    investigation_id: UUID,
    node: str,
    kind: NodeKind,
    record: RecordAgentRun | None,
) -> Iterator[RunScope]:
    """Meter one step and write its `agent_runs` row, however it ends.

    `record=None` meters and discards — a graph driven in a test with no
    database interest still runs through exactly the same code path.
    """
    meter = _Meter()
    token = _current_meter.set(meter)
    scope = RunScope()
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    try:
        yield scope
    except BaseException as exc:
        # The class name, never the message: a message can carry model
        # output or a dataset column name, and this column is read by a UI.
        scope.status = "ERROR"
        scope.error = type(exc).__name__
        raise
    finally:
        _current_meter.reset(token)
        run = AgentRun(
            id=new_id(),
            investigation_id=investigation_id,
            node=node,
            kind=kind,
            status=scope.status,
            error=scope.error,
            duration_ms=int((time.perf_counter() - started) * 1000),
            started_at=started_at,
            llm_calls=meter.llm_calls,
            prompt_tokens=meter.prompt_tokens,
            completion_tokens=meter.completion_tokens,
            model=meter.model,
            correlation_id=current_correlation_id(),
        )
        _write(run, record, raising=scope.status != "ERROR")


def _write(run: AgentRun, record: RecordAgentRun | None, *, raising: bool) -> None:
    """Write the row, without ever masking the step's own exception.

    On the ERROR path a failure to record is logged and dropped: raising from
    a `finally` would replace the exception that actually explains the
    failure with one about bookkeeping. On every other path it propagates —
    notably `agent_runs_deterministic_has_no_tokens`, which exists to fail
    loudly when a node labelled DETERMINISTIC has reached a model.
    """
    if record is None:
        return
    if raising:
        record(run)
        return
    try:
        record(run)
    except Exception:
        _log.exception("agent_run.record_failed", node=run.node)


def metered_node(
    name: str,
    kind: NodeKind,
    fn: Callable[[InvestigationState], dict[str, Any]],
    record: RecordAgentRun | None,
) -> GraphNode:
    """A graph node, run inside its own run scope.

    A node's *handled* failure is a delta carrying one more `NodeError` than
    the state it was given (`InvestigationState.with_error`). That is read
    here rather than asked of each node, so no node can forget to report it.
    """

    def run(state: InvestigationState) -> dict[str, Any]:
        with agent_run_scope(
            investigation_id=state.investigation_id, node=name, kind=kind, record=record
        ) as scope:
            delta = fn(state)
            errors = delta.get("errors")
            if isinstance(errors, list) and len(errors) > len(state.errors):
                scope.failed(errors[-1].code)
            return delta

    return run
