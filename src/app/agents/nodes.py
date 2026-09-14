"""The graph's nodes.

`hld.md` §4.3's node table, implemented. Every node is labelled **LLM** or
**DETERMINISTIC** in its docstring, because that table is the fix for the "six
agents" problem: be explicit about where a model is actually in the loop.
Of the nodes here, two call a model and two do not.

Three rules hold for every node in this module, and they come from ADR-006:

**Nodes take a context, not a database session.** A node receives the state
and a `NodeContext` carrying factories. It opens its own short session, does
its work, and closes it. A session held across a super-step would be a session
held across a checkpoint write, and — at the interrupt — across days.

**Nodes return deltas, not whole states.** LangGraph merges what a node
returns into the state it holds. Returning the whole object would overwrite
concurrent updates and hide which fields a node actually touched.

**Nodes re-fetch.** Nothing large travels in state (see `state.py`), so every
node loads the profile, the findings or the plan rows it needs from Postgres
by id. That is what makes resume-in-another-process work: the second process
has the ids and nothing else, and that is enough.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.agents.state import InvestigationState, NodeError
from app.application.execution import ExecutionService
from app.application.plans import PlanService, leakage_summary
from app.domain.errors import AppError, InvalidInputError, ServiceUnavailableError
from app.domain.llm import LLMError, LLMUnavailableError
from app.domain.plan_validation import LeakageSummary
from app.domain.planning import PlannerPort, PlannerRejectedError
from app.domain.problem_spec import validate_against_profile
from app.infrastructure.logging import get_logger

_log = get_logger("app.agents.nodes")


@dataclass(frozen=True)
class NodeContext:
    """What a node is allowed to reach.

    Factories rather than instances: a node builds a service inside its own
    session scope and lets it go. Passing a live `PlanService` in would mean
    passing a live `Session`, which is precisely what must not outlive a node.
    """

    session_factory: Callable[[], Session]
    plan_service_factory: Callable[[Session], PlanService]
    planner: PlannerPort | None = None
    # Week 9. Optional so the graph can still be driven in tests that have no
    # Docker daemon and no interest in training — `execute_plan` then records
    # the transition and stops, exactly as it did in week 7. Anything that
    # actually needs numbers passes one, and the node says plainly in its
    # result which of the two happened rather than leaving a caller to guess
    # from an empty `experiments` table.
    execution_service_factory: Callable[[Session], ExecutionService] | None = None


def understand_problem(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**LLM** (week 8 onward). Text -> a validated `ProblemSpec`.

    Today this node does the *validation* half only. `hld.md` lists the guard
    as "Pydantic schema; target must exist in the profile", and that guard is
    `domain/problem_spec.validate_against_profile`, built in week 5 precisely
    so this node would be a model call against an existing contract rather
    than a new contract designed under integration pressure.

    The model call is not wired because no provider can be verified in this
    environment (see week 6). What happens instead is honest and useful: the
    spec supplied when the investigation was created is re-validated against
    the profile *at graph time*. That is not a no-op — the profile is fetched
    fresh, so a spec that was valid at creation and is no longer valid now
    fails here rather than three nodes later.
    """
    with context.session_factory() as session:
        service = context.plan_service_factory(session)
        investigation = service.investigation_for_graph(state.investigation_id)
        profile = service.profile_for_graph(state.dataset_version_id)

        spec_dict = investigation.problem_spec or {}
        if not spec_dict:
            return _fail(
                state,
                "understand_problem",
                "NO_PROBLEM_SPEC",
                "the investigation has no problem spec to work from",
            )

        try:
            spec = validate_against_profile(
                task_type=str(spec_dict.get("task_type", "")),
                target=str(spec_dict.get("target", "")),
                time_column=spec_dict.get("time_column"),
                profile=profile,
            )
        except AppError as exc:
            return _fail(state, "understand_problem", "PROBLEM_SPEC_INVALID", str(exc))

    return {
        "problem_spec": {
            "task_type": spec.task_type,
            "target": spec.target,
            "time_column": spec.time_column,
        },
        "current_node": "investigate_dataset",
    }


def investigate_dataset(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**DETERMINISTIC.** Leakage detectors, given the target and time column.

    Reads week 5's findings rather than re-running the detectors. The findings
    are already rows against this immutable dataset version, written by the
    profiling and leakage jobs — recomputing them here would produce a second
    answer to a settled question and burn a 100 MB parse doing it.

    Only column names enter state. The findings themselves stay in
    `dataset_findings`, where they are durable, queryable and already carry
    their detector version.
    """
    with context.session_factory() as session:
        service = context.plan_service_factory(session)
        findings = service.findings_for_graph(state.dataset_version_id)

    summary = leakage_summary(findings)
    _log.info(
        "graph.investigate_dataset",
        investigation_id=str(state.investigation_id),
        critical=len(summary.critical_columns),
        warning=len(summary.warning_columns),
    )
    return {
        "critical_leakage_columns": sorted(summary.critical_columns),
        "warning_leakage_columns": sorted(summary.warning_columns),
        "current_node": "generate_plans",
    }


def generate_plans(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**LLM.** Proposes 2-3 plans; nothing it says is trusted.

    Thin on purpose. Week 6 already built the planner, its three validation
    gates and the reprompt-once policy; this node's job is to call it, persist
    what survives, and translate the two failure modes into state.

    Those two failures are handled differently, and the distinction is
    ADR-010's degraded mode. A provider outage is **retryable** — the
    investigation parks in `NEEDS_LLM` and the same checkpoint resumes cleanly
    when the provider returns. A model that answered badly twice is not
    retryable: retrying it costs money to get the same answer.
    """
    if context.planner is None:
        return _fail(
            state,
            "generate_plans",
            "NO_PLANNER_CONFIGURED",
            "this process has no planner; graph runs require a worker context",
        )

    with context.session_factory() as session:
        service = context.plan_service_factory(session)
        try:
            planned = service.generate_plans_for_graph(
                investigation_id=state.investigation_id,
                leakage=LeakageSummary(
                    critical_columns=frozenset(state.critical_leakage_columns),
                    warning_columns=frozenset(state.warning_leakage_columns),
                ),
            )
        except PlannerRejectedError as exc:
            return _fail(
                state,
                "generate_plans",
                "PLANNER_REJECTED",
                "; ".join(issue.code for issue in exc.issues) or str(exc),
            )
        except LLMUnavailableError as exc:
            # Retryable: the model never got a chance to be wrong.
            return _fail(state, "generate_plans", "LLM_UNAVAILABLE", str(exc), retryable=True)
        except LLMError as exc:
            return _fail(state, "generate_plans", "LLM_ERROR", str(exc))
        except InvalidInputError as exc:
            return _fail(state, "generate_plans", "PLANNING_FAILED", str(exc))

    return {
        "plan_version_ids": [version.id for _plan, version in planned.plans],
        "planner_attempts": planned.attempts,
        "planner_prompt_tokens": planned.prompt_tokens,
        "planner_completion_tokens": planned.completion_tokens,
        "current_node": "await_approval",
    }


def await_approval(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**DETERMINISTIC.** The node the graph is interrupted *before*.

    It does almost nothing, and that is the design. `hld.md` §4.4: the graph
    reaches the interrupt, the checkpointer writes state, the job completes
    and **the worker exits**. The pause is the absence of a running process,
    not a node that waits.

    The graph is compiled with `interrupt_before=["execute_plan"]`, so this
    node runs, records that the graph is parked, and the next super-step never
    starts. Everything after it happens in a different process, later.
    """
    _log.info(
        "graph.await_approval",
        investigation_id=str(state.investigation_id),
        plans=len(state.plan_version_ids),
    )
    return {"current_node": "await_approval"}


def execute_plan(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**DETERMINISTIC.** Where the graph resumes after approval, and trains.

    The interrupt boundary — `interrupt_before=["execute_plan"]` names this
    node rather than the edge into it, so the guard stays attached to the
    thing being guarded when week 11 adds a second route here.

    Week 9 put the real executor underneath without moving that boundary,
    which was the point of week 7 building the boundary first. The node marks
    the execution RUNNING, then hands off to `ExecutionService`, which runs
    the approved plan and its baseline in **one container each** with no
    network, no credentials and a memory ceiling (ADR-005).

    Note what this node does *not* do: it does not catch the executor's
    failures and turn them into graph errors. A container that was OOM-killed
    is a recorded experiment with an `exit_reason`, not a node failure — the
    run happened, and its outcome is evidence. Only being unable to *reach*
    the sandbox is a node failure, because then nothing was learned.
    """
    with context.session_factory() as session:
        service = context.plan_service_factory(session)
        service.mark_execution_running(state.execution_id)

    if context.execution_service_factory is None or state.execution_id is None:
        _log.info(
            "graph.execute_plan.resumed",
            investigation_id=str(state.investigation_id),
            execution_id=str(state.execution_id),
            executed=False,
        )
        return {"current_node": "execute_plan"}

    try:
        with context.session_factory() as session:
            result = context.execution_service_factory(session).execute(state.execution_id)
    except ServiceUnavailableError as exc:
        # A dependency this node needs is down: the Docker daemon, the sandbox
        # image, or object storage — `download_to_file` raises the same type.
        # The code is deliberately *not* `SANDBOX_UNAVAILABLE`: the first
        # version said that, and it labelled a wrong-bucket S3 failure as a
        # sandbox problem, which is the kind of error message that sends
        # somebody to debug the wrong system for an hour. The node cannot tell
        # which dependency failed and does not pretend to; the message, which
        # comes from the adapter that actually failed, says.
        #
        # Reported as a node failure rather than as a failed experiment
        # because nothing ran — there is no result to record — and because it
        # is retryable, so ADR-010 parks the investigation for a clean resume.
        return _fail(
            state,
            "execute_plan",
            "EXECUTION_DEPENDENCY_UNAVAILABLE",
            str(exc),
            retryable=True,
        )

    _log.info(
        "graph.execute_plan.resumed",
        investigation_id=str(state.investigation_id),
        execution_id=str(state.execution_id),
        executed=True,
        was_replayed=result.was_replayed,
        experiments=len(result.experiments),
        exit_reasons=[e.exit_reason for e in result.experiments],
    )
    return {"current_node": "execute_plan"}


def _fail(
    state: InvestigationState,
    node: str,
    code: str,
    message: str,
    *,
    retryable: bool = False,
) -> dict[str, Any]:
    """Record a failure in state instead of raising out of the graph.

    Raising would abort the run and lose the reason with it. Recording keeps
    the checkpoint explainable: a parked investigation can say *why* it
    parked, which is the difference between a user who can act and a user
    looking at a spinner.
    """
    _log.warning(
        "graph.node_failed",
        node=node,
        code=code,
        retryable=retryable,
        investigation_id=str(state.investigation_id),
    )
    return state.with_error(NodeError(node=node, code=code, message=message, retryable=retryable))
