"""Compile the audit graph.

    trace -> reconstruct -> inspect -> [suggest_columns] -> confirm_metadata -> intervene
           -> judge -> [explain] -> END

Every node is labelled LLM or DETERMINISTIC in `NODE_KINDS`, as data (CLAUDE.md §6), and a test
asserts that only `suggest_columns` and `explain` are LLM. `suggest_columns` only proposes --
`domain/skeptic.py`'s rule holds here too: its output is a SUSPECTED candidate, and only an
intervention (drop the column, remeasure) can confirm it. If the notebook does not run, the
graph goes straight to `judge`, which reports UNVERIFIABLE with the reason. `confirm_metadata`
is the one place a human is asked something, and only when the run is interactive.

Runners and the LLM are closed over here, never put in state.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from app.audit.analysis.models import DataFinding, InterveneRequest, InterventionSpec
from app.audit.analysis.runner import AnalysisRunner
from app.audit.graph.state import AuditState, Candidate
from app.audit.inspect.structural import structural_hypotheses
from app.audit.judge.verdict import (
    NEEDS_HUMAN,
    AuditResult,
    Finding,
    FindingStatus,
    Verdict,
    classify,
    overall_verdict,
    require_confirmation,
)
from app.audit.llm.explain import explain
from app.audit.llm.post_outcome import PostOutcomeSuspicion, suggest_post_outcome_columns
from app.audit.reconstruct.plan import ReconstructionPlan, build_plan
from app.audit.trace.runner import TraceRunner
from app.domain.llm import LLMPort

NodeKind = Literal["LLM", "DETERMINISTIC"]

NODE_KINDS: dict[str, NodeKind] = {
    "trace": "DETERMINISTIC",
    "reconstruct": "DETERMINISTIC",
    "inspect": "DETERMINISTIC",
    "confirm_metadata": "DETERMINISTIC",
    "confirm_columns": "DETERMINISTIC",
    "intervene": "DETERMINISTIC",
    "judge": "DETERMINISTIC",
    "suggest_columns": "LLM",
    "explain": "LLM",
}

#: Interventions the engine can measure. Anything else is reported, not run.
TESTABLE = {
    "MOVE_TRANSFORMERS_INTO_FOLDS",
    "MOVE_RESAMPLING_INTO_FOLDS",
    "DROP_COLUMN",
    "GROUP_SPLIT",
    "TIME_SPLIT",
    "DEDUPLICATE_THEN_SPLIT",
}
STRUCTURAL = {"MOVE_TRANSFORMERS_INTO_FOLDS", "MOVE_RESAMPLING_INTO_FOLDS"}


def _candidates(
    structural: list[Any],
    data: list[DataFinding],
    llm_suspects: Sequence[PostOutcomeSuspicion] = (),
) -> list[Candidate]:
    """De-duplicated by (intervention, columns): a scaler and a selector fitted early: one fix.

    An LLM suspicion loses the de-dup race to a deterministic finding on the same column
    (dict.setdefault keeps whichever was inserted first) when both run, which keeps the
    report's text deterministic wherever a measured check already covers the same column.
    """
    seen: dict[tuple[str, tuple[str, ...]], Candidate] = {}
    for h in structural:
        seen.setdefault((h.intervention, ()), Candidate(kind=h.intervention, summary=h.summary))
    for f in data:
        key = (f.intervention, tuple(f.columns))
        seen.setdefault(
            key, Candidate(kind=f.intervention, columns=list(f.columns), summary=f.summary)
        )
    for s in llm_suspects:
        key = ("DROP_COLUMN", (s.column,))
        seen.setdefault(
            key,
            Candidate(
                kind="DROP_COLUMN",
                columns=[s.column],
                summary=f"LLM-suspected, unverified: {s.reason}",
            ),
        )
    return list(seen.values())


def _untested(c: Candidate, why: str) -> Finding:
    return Finding(
        intervention=c.kind,
        columns=c.columns,
        status=FindingStatus.UNVERIFIABLE,
        summary=c.summary,
        detail={"reason": why},
    )


def build_audit_graph(
    *,
    tracer: TraceRunner,
    analyst: AnalysisRunner,
    llm: LLMPort | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    def trace(state: AuditState) -> dict[str, Any]:
        return {"trace": tracer.run(Path(state.path))}

    def reconstruct(state: AuditState) -> dict[str, Any]:
        t = state.trace
        assert t is not None and t.artifact_dir is not None
        plan = build_plan(t.events, t.claimed_score)
        replay = analyst.replay(Path(t.artifact_dir), plan, entity_columns=state.entity_columns)
        notes = (
            []
            if replay.status == "reproduced"
            else [replay.reason or "the replay did not reproduce"]
        )
        return {"plan": plan, "replay": replay, "notes": [*state.notes, *notes]}

    def inspect_(state: AuditState) -> dict[str, Any]:
        assert state.trace is not None and state.replay is not None
        data = list(state.replay.data.findings) if state.replay.data else []
        structural = structural_hypotheses(state.trace)
        return {"structural": structural, "candidates": _candidates(structural, data)}

    def suggest_columns(state: AuditState) -> dict[str, Any]:
        """LLM node (NODE_KINDS). Soft-fails to no suspicions (see suggest_post_outcome_columns).

        A suspicion loses to an existing deterministic candidate on the same column, so the
        report's text stays deterministic wherever a measured check already covers it.
        """
        assert state.trace is not None and llm is not None
        suspects, notes = suggest_post_outcome_columns(state.trace, llm)
        existing = {(c.kind, tuple(c.columns)) for c in state.candidates}
        new_candidates = [
            c for c in _candidates([], [], suspects) if (c.kind, tuple(c.columns)) not in existing
        ]
        return {
            "llm_column_suspicions": suspects,
            "candidates": state.candidates + new_candidates,
            "notes": [*state.notes, *notes],
        }

    def confirm_metadata(state: AuditState) -> dict[str, Any]:
        """Ask which column identifies the entity, when we had to guess it from the features."""
        assert state.replay is not None and state.trace is not None and state.trace.artifact_dir
        inferred = next(
            (
                f
                for f in (state.replay.data.findings if state.replay.data else [])
                if f.kind == "ENTITY_OVERLAP" and f.detail.get("inferred")
            ),
            None,
        )
        if inferred is None:
            return {}
        answer = interrupt(
            {
                "question": "entity_columns",
                "inferred": inferred.columns,
                "message": (
                    "Rows appear to repeat per entity. These columns were inferred as the entity "
                    "key; give the right column(s), or accept."
                ),
            }
        )
        # Resumed with a dict: LangGraph treats a bare `None` resume value as "no value".
        given = answer.get("columns") if isinstance(answer, dict) else None
        chosen = [c for c in (given or []) if isinstance(c, str)]
        if not chosen or chosen == inferred.columns:
            return {}
        # The user named a different key: redo the replay's data checks with it.
        replay = analyst.replay(
            Path(state.trace.artifact_dir),
            state.plan or build_plan([], None),
            entity_columns=chosen,
        )
        data = list(replay.data.findings) if replay.data else []
        return {
            "entity_columns": chosen,
            "replay": replay,
            "candidates": _candidates(state.structural, data),
        }

    def confirm_columns(state: AuditState) -> dict[str, Any]:
        """Ask whether the columns a drop would test were recorded after the outcome.

        Asked before measuring, because a score drop cannot answer it (verdict.NEEDS_HUMAN).
        """
        columns = sorted(
            {col for c in state.candidates if c.kind in NEEDS_HUMAN for col in c.columns}
        )
        if not columns:
            return {}
        answer = interrupt(
            {
                "question": "post_outcome_columns",
                "candidates": columns,
                "message": (
                    "These columns may be recorded only after the outcome is known. Name the "
                    "ones that are (they leak); leave the rest out, they are legitimate features."
                ),
            }
        )
        given = answer.get("columns") if isinstance(answer, dict) else None
        return {"post_outcome_columns": [c for c in (given or []) if c in columns]}

    def intervene(state: AuditState) -> dict[str, Any]:
        assert state.plan is not None and state.replay is not None and state.trace is not None
        plan, replay = state.plan, state.replay
        findings: list[Finding] = []
        runnable: list[Candidate] = []
        for c in state.candidates:
            if c.kind not in TESTABLE:
                findings.append(_untested(c, "this intervention is not supported yet"))
            elif plan.kind == "unverifiable":
                findings.append(_untested(c, "no reproducible pipeline was reconstructed"))
            elif c.kind in STRUCTURAL and replay.status != "reproduced":
                findings.append(
                    _untested(
                        c,
                        "the unchanged replay did not reproduce the claimed score, so a "
                        "structural fix cannot be measured against it",
                    )
                )
            else:
                runnable.append(c)
        confirmed: list[InterventionSpec] = []
        if runnable:
            specs = [InterventionSpec(kind=c.kind, columns=c.columns) for c in runnable]  # type: ignore[arg-type]
            result = analyst.intervene(
                Path(state.trace.artifact_dir or "."),
                InterveneRequest(plan=plan, specs=specs, repeats=state.repeats),
            )
            for c, spec, measurement in zip(runnable, specs, result.measurements, strict=True):
                status, numbers = require_confirmation(
                    c.kind, c.columns, *classify(measurement), state.post_outcome_columns
                )
                findings.append(
                    Finding(
                        intervention=c.kind,
                        columns=c.columns,
                        status=status,
                        measured_drop=numbers.get("measured_drop"),
                        ci_low=numbers.get("ci_low"),
                        ci_high=numbers.get("ci_high"),
                        repeats=numbers.get("repeats", 0),
                        varies=numbers.get("varies"),
                        summary=c.summary,
                        detail={
                            k: numbers[k] for k in ("reason", "needs_confirmation") if k in numbers
                        },
                    )
                )
                if status is FindingStatus.CONFIRMED:
                    confirmed.append(spec)
        return {"findings": findings, "confirmed": confirmed}

    def judge(state: AuditState) -> dict[str, Any]:
        t = state.trace
        claimed = t.claimed_score.value if t and t.claimed_score else None
        if t is None or not t.ok or t.artifact_dir is None or state.plan is None:
            error = (t.error if t else None) or "unknown error"
            return {
                "result": AuditResult(
                    verdict=Verdict.UNVERIFIABLE,
                    claimed_score=claimed,
                    corrected_score=None,
                    findings=[],
                    notes=[f"the notebook did not run to completion: {error}"]
                    + ([t.environment_note] if t and t.environment_note else []),
                )
            }
        notes = list(state.notes)
        if t.environment_note:
            notes.append(t.environment_note)
        pending = sorted(
            {c for f in state.findings for c in f.detail.get("needs_confirmation", [])}
        )
        untested = [
            f.intervention for f in state.findings if f.status is FindingStatus.UNVERIFIABLE
        ]
        if untested:
            notes.append(
                "not called trustworthy: "
                + ", ".join(sorted(set(untested)))
                + " could not be tested (see each finding's reason)"
            )
        if pending:
            notes.append(
                "removing " + ", ".join(pending) + " lowers the score, which a leak and a strong "
                "legitimate feature both do; rerun with --ask to say whether it is recorded after "
                "the outcome"
            )
        corrected = _corrected(analyst, Path(t.artifact_dir), state.plan, state.confirmed,
                               state.findings, claimed, state.repeats, notes)  # fmt: skip
        pipeline = (
            analyst.describe(Path(t.artifact_dir), state.plan).description
            if state.plan.kind != "unverifiable"
            else None
        )
        return {
            "result": AuditResult(
                verdict=overall_verdict(state.findings, state.replay, claimed),
                claimed_score=claimed,
                corrected_score=corrected,
                findings=state.findings,
                replay=state.replay,
                pipeline=pipeline,
                notes=notes,
            )
        }

    def explain_(state: AuditState) -> dict[str, Any]:
        assert state.result is not None and llm is not None
        return {"result": explain(state.result, llm)}

    graph = StateGraph(AuditState)
    graph.add_node("trace", trace)
    graph.add_node("reconstruct", reconstruct)
    graph.add_node("inspect", inspect_)
    graph.add_node("suggest_columns", suggest_columns)
    graph.add_node("confirm_metadata", confirm_metadata)
    graph.add_node("confirm_columns", confirm_columns)
    graph.add_node("intervene", intervene)
    graph.add_node("judge", judge)
    graph.add_node("explain", explain_)

    def after_trace(state: AuditState) -> str:
        t = state.trace
        return "reconstruct" if t is not None and t.ok and t.artifact_dir else "judge"

    def after_inspect(state: AuditState) -> str:
        return "confirm_metadata" if state.interactive else "intervene"

    def route_after_inspect(state: AuditState) -> str:
        return "suggest_columns" if state.use_llm and llm is not None else after_inspect(state)

    def after_judge(state: AuditState) -> str:
        return "explain" if state.use_llm and llm is not None and state.result is not None else END

    graph.add_edge(START, "trace")
    graph.add_conditional_edges("trace", after_trace, ["reconstruct", "judge"])
    graph.add_edge("reconstruct", "inspect")
    graph.add_conditional_edges(
        "inspect", route_after_inspect, ["suggest_columns", "confirm_metadata", "intervene"]
    )
    graph.add_conditional_edges("suggest_columns", after_inspect, ["confirm_metadata", "intervene"])
    graph.add_edge("confirm_metadata", "confirm_columns")
    graph.add_edge("confirm_columns", "intervene")
    graph.add_edge("intervene", "judge")
    graph.add_conditional_edges("judge", after_judge, ["explain", END])
    graph.add_edge("explain", END)
    return graph.compile(checkpointer=MemorySaver(serde=_serde()))


#: Modules whose types the audit state holds. Every checkpoint read warned once per type
#: ("Deserializing unregistered type ..."), flooding `edml audit`'s terminal before the verdict.
_STATE_MODULES = (
    "app.audit.graph.state",
    "app.audit.judge.verdict",
    "app.audit.analysis.models",
    "app.audit.trace.model",
    "app.audit.reconstruct.plan",
)


def _serde() -> JsonPlusSerializer:
    """Allow exactly edml's own state types (Pydantic models and enums) to be read back."""
    import enum
    import importlib
    import inspect

    from pydantic import BaseModel

    allowed = [
        obj
        for name in _STATE_MODULES
        for _, obj in inspect.getmembers(importlib.import_module(name), inspect.isclass)
        if obj.__module__ == name and issubclass(obj, BaseModel | enum.Enum)
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed)


def _corrected(
    analyst: AnalysisRunner,
    artifact: Path,
    plan: ReconstructionPlan,
    confirmed: list[InterventionSpec],
    findings: list[Finding],
    claimed: float | None,
    repeats: int,
    notes: list[str],
) -> float | None:
    """The score with every confirmed fix applied together. Measured, not subtracted: two
    fixes overlap, so the sum of single drops would over-correct."""
    if claimed is None or not confirmed:
        return claimed
    combined = analyst.intervene(
        artifact, InterveneRequest(plan=plan, specs=confirmed, repeats=repeats, mode="combined")
    ).measurements[0]
    if combined.status == "measured":
        return sum(combined.fixed_scores) / len(combined.fixed_scores)
    largest = max(f.measured_drop or 0.0 for f in findings if f.status is FindingStatus.CONFIRMED)
    notes.append(
        "the confirmed fixes could not be measured together "
        f"({combined.reason}); the corrected score subtracts only the largest single drop"
    )
    return claimed - largest
