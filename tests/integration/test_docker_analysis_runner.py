"""The analysis worker in a container: the capture is unpickled only here (ADR-015, Rule 1).

Needs Docker and the image:
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app.audit.analysis.runner import DockerAnalysisRunner
from app.audit.reconstruct.plan import build_plan
from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner

pytestmark = pytest.mark.integration

NOTEBOOKS = Path(__file__).resolve().parents[1] / "audit_fixtures" / "notebooks"


@pytest.fixture(scope="module", autouse=True)
def _image_available() -> None:
    probe = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip("trace image not built")


@pytest.mark.parametrize("name", ["fit_before_split", "clean"])
def test_trace_and_replay_both_in_containers_reproduce_the_claim(name: str) -> None:
    trace = DockerTraceRunner().run(NOTEBOOKS / f"{name}.ipynb")
    try:
        assert trace.ok and trace.artifact_dir
        plan = build_plan(trace.events, trace.claimed_score)

        result = DockerAnalysisRunner().replay(Path(trace.artifact_dir), plan)

        assert result.status == "reproduced", result.reason
    finally:
        trace.discard_artifacts()


def test_the_analysis_container_has_no_network_and_a_read_only_capture() -> None:
    command = DockerAnalysisRunner()._command("x", Path("/a"), Path("/o"))

    assert "--network=none" in command and "--read-only" in command
    assert "--cap-drop=ALL" in command and "no-new-privileges" in command
    assert any(part.endswith("target=/input,readonly") for part in command)


def test_a_container_failure_is_unverifiable_not_an_exception(tmp_path: Path) -> None:
    plan = build_plan([], None)
    plan = plan.model_copy(
        update={"kind": "holdout", "split_seq": 1, "claimed_value": 0.9, "metric": "roc_auc_score"}
    )

    result = DockerAnalysisRunner().replay(tmp_path, plan)

    assert result.status == "unverifiable" and result.reason


def test_interventions_run_in_the_container_and_agree_with_the_local_engine() -> None:
    from app.audit.analysis.models import InterveneRequest, InterventionSpec
    from app.audit.analysis.runner import LocalAnalysisRunner

    trace = DockerTraceRunner().run(NOTEBOOKS / "post_outcome_column.ipynb")
    try:
        assert trace.ok and trace.artifact_dir
        plan = build_plan(trace.events, trace.claimed_score)
        request = InterveneRequest(
            plan=plan,
            specs=[InterventionSpec(kind="DROP_COLUMN", columns=["retention_offer_minutes"])],
            repeats=3,
        )

        in_container = DockerAnalysisRunner().intervene(Path(trace.artifact_dir), request)
        locally = LocalAnalysisRunner().intervene(Path(trace.artifact_dir), request)

        [boxed], [plain] = in_container.measurements, locally.measurements
        assert boxed.status == "measured", boxed.reason
        # Same estimators, same data, same seeds: the sandbox must not change the numbers.
        assert boxed.fixed_scores == pytest.approx(plain.fixed_scores, abs=0.002)
    finally:
        trace.discard_artifacts()


def test_describe_runs_in_the_container_and_returns_only_validated_data() -> None:
    trace = DockerTraceRunner().run(NOTEBOOKS / "entity_overlap.ipynb")
    try:
        assert trace.ok and trace.artifact_dir
        plan = build_plan(trace.events, trace.claimed_score)

        described = DockerAnalysisRunner().describe(Path(trace.artifact_dir), plan)

        assert described.description is not None, described.reason
        assert described.description.final is not None
        assert described.description.final.cls == "sklearn.ensemble.RandomForestClassifier"
        assert described.description.split is not None and described.description.split.n_splits == 5
    finally:
        trace.discard_artifacts()
