"""The Docker trace runner (ADR-017): same results as local, plus isolation.

Needs Docker and the image:
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import nbformat
import pytest

from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner, TraceLimits

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures"
NAMES = [
    "clean",
    "fit_before_split",
    "smote_before_split",
    "entity_overlap",
    "time_leak",
    "post_outcome_column",
]
TRUTH = {
    r["name"]: r
    for r in json.loads((FIXTURES / "truth.json").read_text(encoding="utf-8"))["fixtures"]
}


@pytest.fixture(scope="module", autouse=True)
def _image_available() -> None:
    probe = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.fail(f"image {DEFAULT_IMAGE} is missing; build it with deploy/trace.Dockerfile")


def _notebook(path: Path, *cells: str) -> Path:
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(c) for c in cells]
    nbformat.write(nb, str(path))
    return path


@pytest.mark.parametrize("name", NAMES)
def test_every_golden_fixture_traces_in_the_container(name: str, tmp_path: Path) -> None:
    """Week 1's exit, Docker half: same six fixtures, same claimed scores."""
    # Copy the fixture alone into a directory, so only it is mounted.
    target = tmp_path / f"{name}.ipynb"
    target.write_bytes((FIXTURES / "notebooks" / f"{name}.ipynb").read_bytes())

    trace = DockerTraceRunner(limits=TraceLimits(total_timeout=600)).run(target)

    assert trace.ok, trace.error
    assert trace.runner == "docker"
    assert trace.claimed_score is not None
    assert trace.claimed_score.value == pytest.approx(TRUTH[name]["claimed_score"], abs=0.005)
    assert any(e["call"] == "fit" for e in trace.events)
    # The container wrote a capture the parent can describe but not open.
    assert trace.capture is not None and trace.capture.items
    assert (Path(trace.artifact_dir or "") / "capture.pkl").exists()
    trace.discard_artifacts()


def test_the_container_has_no_network_and_cannot_write_input_or_root(tmp_path: Path) -> None:
    """The reason `--docker` exists. Hostile-by-design code runs, and every
    escape it tries is refused; the run itself still succeeds, because the
    cell catches each failure and prints it."""
    target = _notebook(
        tmp_path / "hostile.ipynb",
        "import socket\n"
        "def attempt(label, fn):\n"
        "    try:\n"
        "        fn(); print(label, 'ALLOWED')\n"
        "    except Exception as e:\n"
        "        print(label, 'BLOCKED', type(e).__name__)\n"
        "attempt('network', lambda: socket.create_connection(('1.1.1.1', 80), timeout=3))\n"
        "attempt('dns', lambda: socket.getaddrinfo('example.com', 80))\n"
        "attempt('write-input', lambda: open('/input/pwned.txt', 'w').write('x'))\n"
        "attempt('write-root', lambda: open('/pwned.txt', 'w').write('x'))\n"
        "attempt('write-etc', lambda: open('/etc/pwned', 'w').write('x'))\n",
    )

    trace = DockerTraceRunner(limits=TraceLimits(total_timeout=120)).run(target)

    assert trace.ok, trace.error
    for label in ("network", "dns", "write-input", "write-root", "write-etc"):
        assert f"{label} BLOCKED" in trace.stdout, trace.stdout
    assert "ALLOWED" not in trace.stdout
    assert not (tmp_path / "pwned.txt").exists()


def test_the_input_mount_is_read_only_on_the_host_side_too(tmp_path: Path) -> None:
    target = _notebook(tmp_path / "w.ipynb", "open('/input/new.txt', 'w')")

    trace = DockerTraceRunner(limits=TraceLimits(total_timeout=120)).run(target)

    assert not trace.ok
    assert not (tmp_path / "new.txt").exists()


def test_a_notebook_over_budget_is_stopped_and_the_container_is_gone(tmp_path: Path) -> None:
    target = _notebook(tmp_path / "slow.ipynb", "import time; time.sleep(600)")

    trace = DockerTraceRunner(
        limits=TraceLimits(total_timeout=8, cell_timeout=600, kill_grace_seconds=20)
    ).run(target)

    assert trace.timed_out and not trace.ok
    left = subprocess.run(  # noqa: S603, S607
        ["docker", "ps", "-aq", "--filter", "name=edml-trace-"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert left.stdout.strip() == "", "a trace container outlived its run"


def test_a_notebook_that_exhausts_memory_is_reported_not_hung(tmp_path: Path) -> None:
    target = _notebook(tmp_path / "oom.ipynb", "x = bytearray(4 * 1024**3)\nx[:] = b'a' * len(x)")

    trace = DockerTraceRunner(limits=TraceLimits(memory_mb=256, total_timeout=120)).run(target)

    assert not trace.ok


def test_parallel_work_runs_in_the_container_under_the_hooks(tmp_path: Path) -> None:
    """`StackingClassifier(n_jobs=-1)` ships `cross_val_predict` to joblib's worker processes, and
    a scorer built from a metric ships the metric. Under the hooks both once failed to pickle
    ("Could not pickle the task"), which ended a real notebook's audit (2026-12-19). In the
    container the workers are separate processes under the same limits, read-only rootfs and
    no network, so this is checked here and not only locally."""
    nb = _notebook(
        tmp_path / "parallel.ipynb",
        "from sklearn.datasets import make_classification\n"
        "from sklearn.ensemble import StackingClassifier\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import f1_score, make_scorer\n"
        "from sklearn.model_selection import GridSearchCV\n"
        "from sklearn.tree import DecisionTreeClassifier\n"
        "X, y = make_classification(n_samples=300, random_state=0)",
        "StackingClassifier(estimators=[('t', DecisionTreeClassifier(random_state=0))],\n"
        "    final_estimator=LogisticRegression(), cv=3, n_jobs=-1).fit(X, y)",
        "GridSearchCV(DecisionTreeClassifier(random_state=0), {'max_depth': [2, 3]},\n"
        "    scoring=make_scorer(f1_score), cv=3, n_jobs=-1).fit(X, y)\n"
        "print('PARALLEL OK')",
    )

    trace = DockerTraceRunner().run(nb)
    try:
        assert trace.ok, trace.error
        assert "PARALLEL OK" in trace.stdout
    finally:
        trace.discard_artifacts()
