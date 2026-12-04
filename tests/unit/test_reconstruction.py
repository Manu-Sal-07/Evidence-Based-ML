"""Week 2 reconstruction: the unchanged replay must reproduce each fixture's claimed score.

Each fixture is traced for real, planned (pure), then replayed in the analysis worker
subprocess. A replay outside 0.005 would make structural interventions UNVERIFIABLE, so
all six reproducing is the week-2 exit for this stage.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from app.audit.analysis.models import FIDELITY_TOLERANCE, ReplayResult
from app.audit.analysis.runner import LocalAnalysisRunner, read_result
from app.audit.reconstruct.plan import ReconstructionPlan, build_plan
from app.audit.trace.model import PipelineTrace
from app.audit.trace.runner import LocalTraceRunner

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures" / "notebooks"
NAMES = [
    "clean",
    "fit_before_split",
    "smote_before_split",
    "entity_overlap",
    "time_leak",
    "post_outcome_column",
]
EXPECTED_KIND = {"fit_before_split": "holdout", "smote_before_split": "holdout"}


def _script(name: str, dest: Path) -> Path:
    nb = json.loads((FIXTURES / f"{name}.ipynb").read_text(encoding="utf-8"))
    dest.write_text(
        "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"),
        encoding="utf-8",
    )
    return dest


@pytest.fixture(scope="module")
def traces(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, PipelineTrace]]:
    work = tmp_path_factory.mktemp("recon")
    runner = LocalTraceRunner(total_timeout=600)
    out = {n: runner.run(_script(n, work / f"{n}.py")) for n in NAMES}
    yield out
    for trace in out.values():
        trace.discard_artifacts()


@pytest.fixture(scope="module")
def results(traces: dict[str, PipelineTrace]) -> dict[str, tuple[ReconstructionPlan, ReplayResult]]:
    runner = LocalAnalysisRunner(timeout=300)
    out = {}
    for name, trace in traces.items():
        plan = build_plan(trace.events, trace.claimed_score)
        assert trace.artifact_dir is not None
        out[name] = (plan, runner.replay(Path(trace.artifact_dir), plan))
    return out


@pytest.mark.parametrize("name", NAMES)
def test_every_fixture_reproduces_its_claimed_score_within_tolerance(name, results) -> None:
    _, result = results[name]

    assert result.status == "reproduced", result.reason
    assert result.abs_diff is not None and result.abs_diff <= FIDELITY_TOLERANCE
    assert result.structural_interventions_allowed


@pytest.mark.parametrize("name", NAMES)
def test_plan_kind_matches_how_the_notebook_splits(name, results) -> None:
    plan, result = results[name]

    assert plan.kind == EXPECTED_KIND.get(name, "cv")
    assert result.coverage.split_kind == plan.kind
    assert result.coverage.final_estimator is not None


def test_a_holdout_with_no_post_split_transform_reports_that_in_coverage(results) -> None:
    """fit_before_split trains on arrays already scaled and selected, so nothing is refit
    after the split. Coverage must say so rather than imply a clean pipeline."""
    plan, result = results["fit_before_split"]

    assert plan.post_split_seqs == ()
    assert result.coverage.post_split_steps == []


def test_no_claimed_score_is_unverifiable_not_a_guess() -> None:
    plan = build_plan([], None)

    result = LocalAnalysisRunner().replay(Path("."), plan)

    assert plan.kind == "unverifiable"
    assert result.status == "unverifiable"
    assert not result.structural_interventions_allowed


def test_a_missing_capture_is_unverifiable_with_a_reason(traces, tmp_path) -> None:
    trace = traces["clean"]
    plan = build_plan(trace.events, trace.claimed_score)

    result = LocalAnalysisRunner(timeout=120).replay(tmp_path, plan)

    assert result.status == "unverifiable"
    assert result.reason


def test_a_hostile_result_file_is_rejected_not_trusted(tmp_path) -> None:
    plan = ReconstructionPlan(kind="unverifiable", reasons=("x",))
    for body in (
        '{"status": "reproduced", "extra": 1}',
        "not json",
        '{"status": "reproduced", "replayed_score": "0.9"}',
    ):
        path = tmp_path / "r.json"
        path.write_text(body, encoding="utf-8")
        assert read_result(path, plan, FIDELITY_TOLERANCE).status == "unverifiable"
    path.write_text("x" * 2_000_000, encoding="utf-8")
    assert "large" in (read_result(path, plan, FIDELITY_TOLERANCE).reason or "")


#: Week-2 exit: each planted data bug yields exactly its finding; every other fixture yields none.
EXPECTED_DATA_FINDING = {
    "entity_overlap": ("ENTITY_OVERLAP", "GROUP_SPLIT"),
    "time_leak": ("TIME_ORDER_IGNORED", "TIME_SPLIT"),
    "post_outcome_column": ("TARGET_PROXY_COLUMN", "DROP_COLUMN"),
}


@pytest.mark.parametrize("name", NAMES)
def test_each_planted_data_bug_yields_its_finding_and_nothing_else(name, results) -> None:
    _, result = results[name]

    assert result.data is not None and result.data.skipped is None
    got = [(f.kind, f.intervention) for f in result.data.findings]
    assert got == ([EXPECTED_DATA_FINDING[name]] if name in EXPECTED_DATA_FINDING else []), (
        "the clean notebook especially must produce no hypothesis"
    )
