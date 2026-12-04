"""`run_audit`: trace → reconstruct → inspect → intervene → judge, for one notebook or script.

The one function the CLI (Week 4), the MCP server (Week 5) and the acceptance test call.
It is a plain sequence on purpose; Week 4 puts the same stages into a LangGraph graph
without changing what any stage does.

Where the user's code runs: only in `trace_runner.run` (ADR-016). Everything that opens the
capture is `analysis_runner`, a subprocess or a container (ADR-015, Rule 1). This module sees
JSON models only.
"""

from __future__ import annotations

from pathlib import Path

from app.audit.analysis.models import (
    DEFAULT_REPEATS,
    DataFinding,
    InterveneRequest,
    InterventionSpec,
)
from app.audit.analysis.runner import AnalysisRunner, LocalAnalysisRunner
from app.audit.inspect.hypothesis import Hypothesis
from app.audit.inspect.structural import structural_hypotheses
from app.audit.judge.verdict import (
    AuditResult,
    Finding,
    FindingStatus,
    Verdict,
    classify,
    overall_verdict,
)
from app.audit.reconstruct.plan import ReconstructionPlan, build_plan
from app.audit.trace.model import PipelineTrace
from app.audit.trace.runner import LocalTraceRunner, TraceRunner

_STRUCTURAL = {
    "MOVE_TRANSFORMERS_INTO_FOLDS": "preprocessing fitted on rows later used for validation",
    "MOVE_RESAMPLING_INTO_FOLDS": "resampling done before the split",
}
#: What each hypothesis kind asks us to test. Anything not mapped is reported, not run.
_TESTABLE = {
    "MOVE_TRANSFORMERS_INTO_FOLDS",
    "MOVE_RESAMPLING_INTO_FOLDS",
    "DROP_COLUMN",
    "GROUP_SPLIT",
    "TIME_SPLIT",
    "DEDUPLICATE_THEN_SPLIT",
}


def _candidates(
    structural: list[Hypothesis], data: list[DataFinding]
) -> dict[tuple[str, tuple[str, ...]], str]:
    """(intervention, columns) -> why it was proposed. De-duplicated: two structural
    hypotheses with the same fix (a scaler and a selector fitted early) are one test."""
    out: dict[tuple[str, tuple[str, ...]], str] = {}
    for h in structural:
        out.setdefault((h.intervention, ()), h.summary)
    for f in data:
        out.setdefault((f.intervention, tuple(f.columns)), f.summary)
    return out


def run_audit(
    path: Path,
    *,
    use_llm: bool = False,
    trace_runner: TraceRunner | None = None,
    analysis_runner: AnalysisRunner | None = None,
    repeats: int = DEFAULT_REPEATS,
) -> AuditResult:
    if use_llm:
        raise NotImplementedError("LLM nodes arrive in Week 4; run with use_llm=False")
    tracer = trace_runner or LocalTraceRunner()
    analyst = analysis_runner or LocalAnalysisRunner()

    trace = tracer.run(path)
    try:
        return _judge(trace, analyst, repeats)
    finally:
        trace.discard_artifacts()


def _judge(trace: PipelineTrace, analyst: AnalysisRunner, repeats: int) -> AuditResult:
    claimed = trace.claimed_score.value if trace.claimed_score else None
    if not trace.ok or trace.artifact_dir is None:
        return AuditResult(
            verdict=Verdict.UNVERIFIABLE,
            claimed_score=claimed,
            corrected_score=None,
            findings=[],
            notes=[f"the notebook did not run to completion: {trace.error or 'unknown error'}"],
        )
    plan = build_plan(trace.events, trace.claimed_score)
    artifact = Path(trace.artifact_dir)
    replay = analyst.replay(artifact, plan)
    notes = (
        [] if replay.status == "reproduced" else [replay.reason or "the replay did not reproduce"]
    )

    data = list(replay.data.findings) if replay.data else []
    candidates = _candidates(structural_hypotheses(trace), data)

    findings: list[Finding] = []
    runnable: list[InterventionSpec] = []
    for (kind, columns), summary in candidates.items():
        if kind not in _TESTABLE:
            findings.append(
                _untested(kind, columns, summary, "this intervention is not supported yet")
            )
        elif plan.kind == "unverifiable":
            findings.append(
                _untested(kind, columns, summary, "no reproducible pipeline was reconstructed")
            )
        elif kind in _STRUCTURAL and replay.status != "reproduced":
            findings.append(
                _untested(
                    kind, columns, summary,
                    "the unchanged replay did not reproduce the claimed score, so a structural "
                    "fix cannot be measured against it",
                )
            )  # fmt: skip
        else:
            runnable.append(InterventionSpec(kind=kind, columns=list(columns)))  # type: ignore[arg-type]

    confirmed: list[InterventionSpec] = []
    if runnable:
        result = analyst.intervene(
            artifact, InterveneRequest(plan=plan, specs=runnable, repeats=repeats)
        )
        for spec, measurement in zip(runnable, result.measurements, strict=True):
            status, numbers = classify(measurement)
            summary = candidates[(spec.kind, tuple(spec.columns))]
            findings.append(
                Finding(
                    intervention=spec.kind,
                    columns=spec.columns,
                    status=status,
                    measured_drop=numbers.get("measured_drop"),
                    ci_low=numbers.get("ci_low"),
                    ci_high=numbers.get("ci_high"),
                    repeats=numbers.get("repeats", 0),
                    varies=numbers.get("varies"),
                    summary=summary,
                    detail={"reason": numbers["reason"]} if "reason" in numbers else {},
                )
            )
            if status is FindingStatus.CONFIRMED:
                confirmed.append(spec)

    pipeline = analyst.describe(artifact, plan).description if plan.kind != "unverifiable" else None
    corrected = _corrected(analyst, artifact, plan, confirmed, findings, claimed, repeats, notes)
    return AuditResult(
        verdict=overall_verdict(findings, replay, claimed),
        claimed_score=claimed,
        corrected_score=corrected,
        findings=findings,
        replay=replay,
        pipeline=pipeline,
        notes=notes,
    )


def _untested(kind: str, columns: tuple[str, ...], summary: str, why: str) -> Finding:
    return Finding(
        intervention=kind,
        columns=list(columns),
        status=FindingStatus.UNVERIFIABLE,
        summary=summary,
        detail={"reason": why},
    )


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
    fixes overlap (dropping a leaky column also removes what grouping would have caught), so
    the sum of single drops would over-correct."""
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
