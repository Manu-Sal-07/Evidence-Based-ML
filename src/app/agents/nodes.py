"""The graph's nodes.

`hld.md` §4.3's node table, implemented. Every node is labelled **LLM** or
**DETERMINISTIC** in its docstring, because that table is the fix for the "six
agents" problem: be explicit about where a model is actually in the loop.
Of the nine nodes here, `generate_plans` and `revise_plan` call a model to
propose something nothing else in the system will invent; `skeptic` and
`decide` make a narrow, best-effort model call for prose *after* their real
output — a verdict, a recommendation — is already final; the other five never
touch a model at all. That breakdown is the honest answer to "how many of
your agents are really agents?"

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

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.agents.state import InvestigationState, NodeError
from app.application.decision import DecisionService
from app.application.evidence import EvidenceService
from app.application.execution import ExecutionService
from app.application.plans import PlanService, leakage_summary
from app.application.skeptic import SkepticService
from app.domain.entities import AgentRun, SkepticReport
from app.domain.errors import AppError, InvalidInputError, ServiceUnavailableError
from app.domain.llm import LLMError, LLMPort, LLMRequest, LLMUnavailableError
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
    # Week 10. Optional for the same reason as the executor above: a graph
    # driven in a test with no experiments has nothing to derive evidence
    # from, and the node says so in its log rather than failing.
    evidence_service_factory: Callable[[Session], EvidenceService] | None = None
    # Week 11. `SkepticService` and `DecisionService` are deterministic-core
    # services the same way `EvidenceService` is — neither constructor takes
    # an LLM. `llm` is separate and raw: `skeptic`'s narration is a single
    # best-effort completion with no retry and no schema, so it is called
    # directly rather than through a dedicated wrapper class that would exist
    # to make one call.
    skeptic_service_factory: Callable[[Session], SkepticService] | None = None
    decision_service_factory: Callable[[Session], DecisionService] | None = None
    llm: LLMPort | None = None
    # Week 14. Writes one `agent_runs` row per node execution, in its own
    # transaction (`agents/metering.py`). Optional like the factories above:
    # a graph driven without it is metered identically and simply not stored.
    record_agent_run: Callable[[AgentRun], None] | None = None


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


def collect_evidence(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**DETERMINISTIC.** Measurements become citable evidence.

    `hld.md` §4.3: "metrics → evidence rows + provenance". The node is thin
    on purpose — every decision it could get wrong lives in
    `domain/evidence.py`, where it is a pure function over literals and is
    tested as one.

    **It runs after a failed experiment too, and that is deliberate.** Week 9
    records an OOM kill as an experiment with an `exit_reason` rather than as
    a node error, so the graph still arrives here. There are no metrics to
    summarise, so no MODEL_PERFORMANCE row is written — but the leakage
    signals and the profile summary still are, because they were true before
    the container died and are the evidence a user needs in order to decide
    what to change. An investigation that failed to train and therefore
    recorded nothing at all would be the unhelpful version of this.

    Nothing here can call a model. `EvidenceService` takes no `LLMPort`, so
    the prime directive's "deterministic code calculates" is a property of
    the constructor rather than a promise in a docstring.
    """
    if context.evidence_service_factory is None or state.execution_id is None:
        _log.info(
            "graph.collect_evidence.skipped",
            investigation_id=str(state.investigation_id),
            reason="no evidence service in this context",
        )
        return {"current_node": "collect_evidence"}

    with context.session_factory() as session:
        collected = context.evidence_service_factory(session).collect(state.execution_id)

    _log.info(
        "graph.collect_evidence",
        investigation_id=str(state.investigation_id),
        execution_id=str(state.execution_id),
        evidence=len(collected.evidence),
        claims=len(collected.claims),
        links=len(collected.links),
        was_replayed=collected.was_replayed,
    )
    return {
        "evidence_count": len(collected.evidence),
        "current_node": "collect_evidence",
    }


# The longest narrative text this node ever stores. Model output bound for a
# TEXT column, capped at the boundary where it enters the system — the same
# reason `agents/planner.py`'s `_MAX_RATIONALE_CHARS` exists.
_MAX_NARRATIVE_CHARS = 2000

# `hld.md` §4.3: "revise_plan --> AWAIT_APPROVAL : revisions < 2". A literal
# 2, matching `investigations_revision_count_check`'s `<= 2` and mirrored in
# `graph.py`'s routing — visible in both places rather than hidden behind a
# configurable, the same choice `agents/planner.py` makes for "reprompt once".
MAX_REVISIONS = 2


def skeptic(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**DETERMINISTIC checks, LLM narration only.** Judges one execution.

    `hld.md` §4.3: "findings → verdict via a rules policy; LLM writes the
    prose." The verdict is committed to `skeptic_reports` before an LLM is
    ever called — `SkepticService.evaluate` takes no `LLMPort`, so there is
    no code path through which a model could influence it. Narration is a
    second, separate, best-effort write: it is called inline here rather
    than through a dedicated wrapper class, because it is one completion
    with no retry and no schema, and a class would exist only to make that
    one call.

    A failed or unreachable narration call costs a paragraph of prose, never
    the verdict — `skeptic_reports.narrative` is nullable for exactly this,
    and the report was already committed by the time narration is attempted.
    """
    if context.skeptic_service_factory is None or state.execution_id is None:
        _log.info(
            "graph.skeptic.skipped",
            investigation_id=str(state.investigation_id),
            reason="no skeptic service in this context",
        )
        return {"current_node": "skeptic"}

    with context.session_factory() as session:
        evaluation = context.skeptic_service_factory(session).evaluate(state.execution_id)
    report = evaluation.report

    if context.llm is not None and not evaluation.was_replayed:
        try:
            response = context.llm.complete(
                LLMRequest(
                    system=_skeptic_narration_system_prompt(),
                    user=_skeptic_narration_user_prompt(report),
                    tier="standard",
                    max_output_tokens=512,
                )
            )
            with context.session_factory() as session:
                context.skeptic_service_factory(session).attach_narrative(
                    report.id, response.text.strip()[:_MAX_NARRATIVE_CHARS]
                )
        except LLMError as exc:
            # Logged, not raised: the verdict already committed, and prose is
            # the only thing this failure costs.
            _log.warning("graph.skeptic.narration_failed", error=str(exc))

    _log.info(
        "graph.skeptic",
        investigation_id=str(state.investigation_id),
        execution_id=str(state.execution_id),
        verdict=report.verdict,
        findings=len(report.findings),
        was_replayed=evaluation.was_replayed,
    )
    return {"skeptic_verdict": report.verdict, "current_node": "skeptic"}


def revise_plan(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**LLM.** A new plan version addressing the Skeptic's findings.

    Only reached when `graph.py`'s routing has already checked
    `revision_count < MAX_REVISIONS` — this node always attempts exactly one
    revision when it runs, and never decides on its own whether the budget
    allows it. That split (route decides *whether*, this node decides *what*)
    keeps the bound visible in one place, the routing function, rather than
    duplicated into every node that might need to check it.
    """
    if context.planner is None:
        return _fail(
            state,
            "revise_plan",
            "NO_PLANNER_CONFIGURED",
            "this process has no planner; graph runs require a worker context",
        )
    if context.skeptic_service_factory is None or state.execution_id is None:
        return _fail(
            state,
            "revise_plan",
            "NO_SKEPTIC_REPORT",
            "cannot revise without a judged execution",
        )

    with context.session_factory() as session:
        report = context.skeptic_service_factory(session).report_for_graph(state.execution_id)
        service = context.plan_service_factory(session)
        try:
            result = service.propose_revision_for_graph(
                investigation_id=state.investigation_id, findings=report.findings
            )
        except PlannerRejectedError as exc:
            return _fail(
                state,
                "revise_plan",
                "PLANNER_REJECTED",
                "; ".join(issue.code for issue in exc.issues) or str(exc),
            )
        except LLMUnavailableError as exc:
            return _fail(state, "revise_plan", "LLM_UNAVAILABLE", str(exc), retryable=True)
        except LLMError as exc:
            return _fail(state, "revise_plan", "LLM_ERROR", str(exc))
        except InvalidInputError as exc:
            return _fail(state, "revise_plan", "REVISION_FAILED", str(exc))

    _log.info(
        "graph.revise_plan",
        investigation_id=str(state.investigation_id),
        revision_count=result.revision_count,
        attempts=result.attempts,
    )
    return {
        "plan_version_ids": [result.version.id],
        "revision_count": result.revision_count,
        "planner_attempts": result.attempts,
        "planner_prompt_tokens": state.planner_prompt_tokens + result.prompt_tokens,
        "planner_completion_tokens": state.planner_completion_tokens + result.completion_tokens,
        "current_node": "await_approval",
    }


def decide(state: InvestigationState, context: NodeContext) -> dict[str, Any]:
    """**Deterministic inputs, LLM narration.** The investigation's one final answer.

    `hld.md` §4.3: `decide --> [*]` — the graph ends here regardless of which
    verdict got it here. `DecisionService.decide` computes `recommendation`
    and `confidence` from the verdict alone, before narration is even
    attempted, so a total LLM outage still leaves a complete, meaningful
    `decisions` row — the same argument `hld.md` §6 makes for surviving an
    LLM-provider outage generally.
    """
    if context.decision_service_factory is None:
        _log.info(
            "graph.decide.skipped",
            investigation_id=str(state.investigation_id),
            reason="no decision service in this context",
        )
        return {"current_node": "decide"}

    with context.session_factory() as session:
        decision = context.decision_service_factory(session).decide(state.investigation_id)

    _log.info(
        "graph.decide",
        investigation_id=str(state.investigation_id),
        recommendation=decision.recommendation,
        confidence=decision.confidence,
        cited_evidence=len(decision.cited_evidence),
    )
    return {"current_node": "decide"}


def _skeptic_narration_system_prompt() -> str:
    return (
        "You explain an already-computed verdict about a machine-learning experiment "
        "result. You output plain prose only, 2-4 sentences, no JSON, no markdown. "
        "You do not choose or change the verdict; it is given to you. Never invent a "
        "number or finding beyond what is given."
    )


def _skeptic_narration_user_prompt(report: SkepticReport) -> str:
    # The findings are wrapped as delimited, labelled DATA (CLAUDE.md §6):
    # a finding's `detail` can carry a dataset column name, which
    # threat-model §99 already treats as attacker-controlled.
    return (
        f"Verdict: {report.verdict}\n"
        "\n"
        "<findings>\n"
        f"{json.dumps(report.findings, default=str)}\n"
        "</findings>\n"
    )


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
