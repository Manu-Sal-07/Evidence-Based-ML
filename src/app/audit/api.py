"""`run_audit`: trace → reconstruct → inspect → intervene → judge (→ explain), for one notebook.

The one function the CLI, the MCP server (Week 5) and the acceptance test call. It builds the
audit graph (`audit/graph/build.py`) and drives it, answering the graph's one human question
through the `ask` callback when the run is interactive. There is no second orchestrator: the
graph is the pipeline.

Where the user's code runs: only in `trace_runner.run` (ADR-016). Everything that opens the
capture is `analysis_runner`, a subprocess or a container (ADR-015, Rule 1). This module sees
JSON models only.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.types import Command

from app.audit.analysis.models import DEFAULT_REPEATS
from app.audit.analysis.runner import AnalysisRunner, LocalAnalysisRunner
from app.audit.graph.build import build_audit_graph
from app.audit.graph.state import AuditState
from app.audit.judge.verdict import AuditResult
from app.audit.trace.runner import LocalTraceRunner, TraceRunner
from app.domain.llm import LLMPort

#: Called with the graph's question (a dict) and returns the answer (a list of column names, or
#: None to accept what was inferred).
Ask = Callable[[dict[str, Any]], list[str] | None]


def run_audit(
    path: Path,
    *,
    use_llm: bool = False,
    llm: LLMPort | None = None,
    trace_runner: TraceRunner | None = None,
    analysis_runner: AnalysisRunner | None = None,
    repeats: int = DEFAULT_REPEATS,
    interactive: bool = False,
    ask: Ask | None = None,
) -> AuditResult:
    if use_llm and llm is None:
        raise ValueError("use_llm=True needs an LLMPort (the optional explanation node)")
    graph = build_audit_graph(
        tracer=trace_runner or LocalTraceRunner(),
        analyst=analysis_runner or LocalAnalysisRunner(),
        llm=llm,
    )
    config: Any = {"configurable": {"thread_id": uuid.uuid4().hex}}
    try:
        out = graph.invoke(
            AuditState(
                path=str(path),
                repeats=repeats,
                interactive=interactive and ask is not None,
                use_llm=use_llm,
            ),  # fmt: skip
            config,
        )
        while out.get("__interrupt__"):
            question = out["__interrupt__"][0].value
            answer = ask(question) if ask else None
            out = graph.invoke(Command(resume={"columns": answer}), config)
        result = out["result"]
        assert isinstance(result, AuditResult)
        return result
    finally:
        trace = graph.get_state(config).values.get("trace")
        if trace is not None:
            trace.discard_artifacts()
