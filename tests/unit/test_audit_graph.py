"""The audit graph, driven with fake runners so every routing decision is tested fast."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from app.audit import api
from app.audit.analysis.models import (
    Coverage,
    DataChecksResult,
    DataFinding,
    DescribeResult,
    InterveneRequest,
    InterveneResult,
    InterventionSpec,
    Measurement,
    ReplayResult,
)
from app.audit.graph import build as graph_build
from app.audit.graph.build import NODE_KINDS, build_audit_graph
from app.audit.judge.verdict import FindingStatus, Verdict
from app.audit.reconstruct.plan import ReconstructionPlan
from app.audit.trace.model import ClaimedScore, PipelineTrace
from app.infrastructure.llm.stub import StubLLM

ENTITY = DataFinding(
    kind="ENTITY_OVERLAP",
    intervention="GROUP_SPLIT",
    summary="rows repeat in groups",
    columns=["attr0"],
    measure=1.0,
    detail={"inferred": True},
)
PLAN = ReconstructionPlan(kind="cv", split_seq=1, metric="roc_auc", claimed_value=0.9)
USER = [0.90, 0.91, 0.89, 0.90, 0.92]


class FakeTracer:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok
        self.artifact_dir: Path | None = None

    def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace:
        if self.ok:
            self.artifact_dir = Path(tempfile.mkdtemp(prefix="edml-fake-"))
        return PipelineTrace(
            runner="local-script",
            ok=self.ok,
            error=None if self.ok else "boom",
            duration_seconds=0.1,
            events=[],
            claimed_score=ClaimedScore(value=0.9, metric="cv:roc_auc", source="printed"),
            artifact_dir=str(self.artifact_dir) if self.artifact_dir else None,
        )


class FakeAnalyst:
    def __init__(self, drop: float = 0.3) -> None:
        self.drop = drop
        self.replays: list[list[str] | None] = []
        self.intervene_modes: list[str] = []

    def replay(
        self, artifact_dir: Path, plan: Any, tolerance: float = 0.005, *, entity_columns=None
    ):
        self.replays.append(entity_columns)
        return ReplayResult(
            status="reproduced",
            replayed_score=0.9,
            claimed_score=0.9,
            abs_diff=0.0,
            coverage=Coverage(split_kind="cv"),
            data=DataChecksResult(findings=[ENTITY]),
        )

    def intervene(self, artifact_dir: Path, request: InterveneRequest) -> InterveneResult:
        self.intervene_modes.append(request.mode)
        groups = [request.specs] if request.mode == "combined" else [[s] for s in request.specs]
        return InterveneResult(
            measurements=[
                Measurement(
                    specs=g,
                    status="measured",
                    user_scores=USER,
                    fixed_scores=[u - self.drop for u in USER],
                )
                for g in groups
            ]
        )

    def describe(self, artifact_dir: Path, plan: Any) -> DescribeResult:
        return DescribeResult(reason="not needed here")


@pytest.fixture(autouse=True)
def _canned_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(graph_build, "build_plan", lambda events, claimed: PLAN)
    monkeypatch.setattr(graph_build, "structural_hypotheses", lambda trace: [])


def _run(tmp_path: Path, **kwargs: Any):
    notebook = tmp_path / "n.py"
    notebook.write_text("print(1)", encoding="utf-8")
    tracer = kwargs.pop("trace_runner", FakeTracer())
    analyst = kwargs.pop("analysis_runner", FakeAnalyst())
    result = api.run_audit(notebook, trace_runner=tracer, analysis_runner=analyst, **kwargs)
    return result, tracer, analyst


def test_only_the_llm_nodes_are_labelled_llm_and_every_node_is_labelled(tmp_path) -> None:
    graph = build_audit_graph(tracer=FakeTracer(), analyst=FakeAnalyst())

    nodes = set(graph.get_graph().nodes) - {"__start__", "__end__"}

    assert nodes == set(NODE_KINDS)
    assert {n for n, kind in NODE_KINDS.items() if kind == "LLM"} == {
        "suggest_columns",
        "explain",
    }


def test_a_confirmed_finding_makes_the_verdict_inflated_and_the_artifacts_are_discarded(
    tmp_path,
) -> None:
    result, tracer, analyst = _run(tmp_path)

    assert result.verdict is Verdict.INFLATED
    assert [f.status for f in result.findings] == [FindingStatus.CONFIRMED]
    assert result.corrected_score == pytest.approx(sum(USER) / 5 - 0.3)
    assert analyst.intervene_modes == ["each", "combined"]
    assert tracer.artifact_dir is not None and not tracer.artifact_dir.exists(), (
        "the capture artifacts must not outlive the audit"
    )


def test_a_notebook_that_does_not_run_is_unverifiable_and_never_reaches_the_analyst(
    tmp_path,
) -> None:
    result, tracer, analyst = _run(tmp_path, trace_runner=FakeTracer(ok=False))

    assert result.verdict is Verdict.UNVERIFIABLE
    assert "boom" in result.notes[0]
    assert analyst.replays == [] and analyst.intervene_modes == []


def test_a_non_interactive_run_never_asks(tmp_path) -> None:
    asked: list[Any] = []

    _run(tmp_path, ask=lambda q: asked.append(q))

    assert asked == []


def test_interactive_run_asks_once_and_a_new_entity_column_redoes_the_data_checks(tmp_path) -> None:
    asked: list[dict[str, Any]] = []

    def ask(question: dict[str, Any]) -> list[str]:
        asked.append(question)
        return ["customer_id"]

    _, _, analyst = _run(tmp_path, interactive=True, ask=ask)

    assert len(asked) == 1 and asked[0]["question"] == "entity_columns"
    assert asked[0]["inferred"] == ["attr0"]
    assert analyst.replays == [None, ["customer_id"]]


def test_accepting_the_inferred_column_does_not_repeat_the_replay(tmp_path) -> None:
    _, _, analyst = _run(tmp_path, interactive=True, ask=lambda q: None)

    assert analyst.replays == [None]


def test_use_llm_without_a_model_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="LLMPort"):
        _run(tmp_path, use_llm=True)


def test_the_llm_node_runs_only_when_asked_and_only_adds_prose(tmp_path) -> None:
    reply = json.dumps(
        {"explanation": "Rows repeat per customer, so validation sees seen customers."}
    )
    quiet = StubLLM([reply])
    plain, _, _ = _run(tmp_path, llm=quiet, use_llm=False)
    assert quiet.call_count == 0 and plain.findings[0].explanation is None

    loud = StubLLM([reply])
    with_prose, _, _ = _run(tmp_path, llm=loud, use_llm=True)

    assert loud.call_count == 1 and with_prose.findings[0].explanation
    assert with_prose.verdict is plain.verdict
    assert with_prose.findings[0].status is plain.findings[0].status
    assert with_prose.corrected_score == plain.corrected_score


def test_the_spec_allow_list_still_guards_the_graph(tmp_path) -> None:
    with pytest.raises(ValueError):
        InterventionSpec(kind="RUN_CODE")  # type: ignore[arg-type]


POST_OUTCOME = DataFinding(
    kind="TARGET_PROXY_COLUMN",
    intervention="DROP_COLUMN",
    summary="a column predicts the target almost perfectly",
    columns=["weight"],
    measure=0.99,
)


class DropAnalyst(FakeAnalyst):
    """Its only candidate is a dropped column, and dropping it lowers the score by 0.3."""

    def replay(
        self, artifact_dir: Path, plan: Any, tolerance: float = 0.005, *, entity_columns=None
    ):
        result = super().replay(artifact_dir, plan, tolerance, entity_columns=entity_columns)
        return result.model_copy(update={"data": DataChecksResult(findings=[POST_OUTCOME])})


def test_a_drop_alone_never_confirms_a_column_and_never_clears_the_notebook(tmp_path) -> None:
    # The Kaggle obesity case: a strong legitimate feature drops the score exactly as a leak would.
    result, _, analyst = _run(tmp_path, analysis_runner=DropAnalyst())

    [finding] = result.findings
    assert finding.status is FindingStatus.SUSPECTED
    assert finding.detail["needs_confirmation"] == ["weight"]
    assert result.verdict is Verdict.UNVERIFIABLE, "an unanswered question is not an all-clear"
    assert analyst.intervene_modes == ["each"], "an unconfirmed drop is not applied"
    assert any("--ask" in n and "weight" in n for n in result.notes)


def test_a_column_the_user_confirms_as_post_outcome_is_confirmed(tmp_path) -> None:
    asked: list[dict[str, Any]] = []

    def ask(question: dict[str, Any]) -> list[str]:
        asked.append(question)
        return ["weight", "not_a_candidate"]

    result, _, _ = _run(tmp_path, analysis_runner=DropAnalyst(), interactive=True, ask=ask)

    assert [q["question"] for q in asked] == ["post_outcome_columns"]
    assert asked[0]["candidates"] == ["weight"]
    assert result.verdict is Verdict.INFLATED
    assert result.findings[0].status is FindingStatus.CONFIRMED


def test_a_column_the_user_calls_legitimate_stays_unconfirmed(tmp_path) -> None:
    result, _, _ = _run(
        tmp_path, analysis_runner=DropAnalyst(), interactive=True, ask=lambda q: None
    )

    assert result.findings[0].status is FindingStatus.SUSPECTED
    assert result.verdict is Verdict.UNVERIFIABLE
