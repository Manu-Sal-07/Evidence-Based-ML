"""Steps assigned into the frame (ADR-025), end to end in containers: trace and analysis both.

`tests/unit/test_column_steps.py` runs the same notebooks with the local runners. The real
audits run in the sandbox, where the analysis worker is a different process, user, working
directory and filesystem (read-only, tmpfs `/tmp`). The first real-notebook bug in this path
(a false CLEARED) was found only by a Docker audit, so the path is held to the same notebooks
here. Needs Docker and the image:
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from app.audit.analysis.runner import DockerAnalysisRunner
from app.audit.api import run_audit
from app.audit.judge.verdict import FindingStatus, Verdict
from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))
from test_column_steps import PARTIAL, SUPERVISED_PROJECTION, TFIDF_PCA  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", autouse=True)
def _image_available() -> None:
    probe = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip("trace image not built")


def _audit(code: str, tmp_path: Path):
    notebook = tmp_path / "nb.py"
    notebook.write_text(code, encoding="utf-8")
    return run_audit(
        notebook,
        use_llm=False,
        trace_runner=DockerTraceRunner(),
        analysis_runner=DockerAnalysisRunner(),
    )


def _move(result):
    [finding] = [f for f in result.findings if f.intervention == "MOVE_TRANSFORMERS_INTO_FOLDS"]
    return finding


def test_a_supervised_step_in_the_frame_is_confirmed_in_the_sandbox(tmp_path) -> None:
    result = _audit(SUPERVISED_PROJECTION, tmp_path)

    finding = _move(result)
    assert finding.status is FindingStatus.CONFIRMED, finding.detail
    assert result.verdict is Verdict.INFLATED
    assert result.corrected_score is not None and result.claimed_score is not None
    assert result.corrected_score < result.claimed_score - 0.05


def test_tfidf_into_randomized_pca_is_moved_in_the_sandbox(tmp_path) -> None:
    result = _audit(TFIDF_PCA, tmp_path)

    finding = _move(result)
    assert finding.status in (FindingStatus.CLEARED, FindingStatus.SUSPECTED), finding.detail
    assert finding.measured_drop is not None and finding.measured_drop != 0.0


def test_a_partial_move_is_untested_in_the_sandbox(tmp_path) -> None:
    result = _audit(PARTIAL, tmp_path)

    finding = _move(result)
    assert finding.status is FindingStatus.UNVERIFIABLE
    assert "not every step" in finding.detail.get("reason", "")
    assert result.verdict is Verdict.UNVERIFIABLE
