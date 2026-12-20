"""ADR-033 in the container: a repository's layout works, and isolation does not relax."""

from __future__ import annotations

import subprocess
from pathlib import Path

import nbformat
import pytest

from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner, TraceLimits

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module", autouse=True)
def _image_available() -> None:
    probe = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.fail(f"image {DEFAULT_IMAGE} is missing; build it with deploy/trace.Dockerfile")


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "notebooks").mkdir()
    (root / "data" / "raw.csv").write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "features.py").write_text(
        "def double(x):\n    return 2 * x\n", encoding="utf-8"
    )
    (root / ".env").write_text("TOKEN=supersecret", encoding="utf-8")
    return root


def test_notebook_reads_parent_data_and_imports_repo_package(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(
        "import pandas as pd\n"
        "from src.features import double\n"
        "df = pd.read_csv('../data/raw.csv')\n"
        "print('ROWS', len(df), 'DOUBLE', double(df.a.sum()))\n"
        "import os; print('ENV', os.path.exists('../.env'))\n"
    )]  # fmt: skip
    nbformat.write(nb, str(root / "notebooks" / "eda.ipynb"))

    trace = DockerTraceRunner(root=root, limits=TraceLimits(total_timeout=120)).run(
        root / "notebooks" / "eda.ipynb"
    )

    assert trace.ok, trace.error
    assert "ROWS 2 DOUBLE 8" in trace.stdout
    assert "ENV False" in trace.stdout, "secrets never enter the sandbox"


def test_a_script_runs_from_the_repository_root(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "train.py").write_text(
        "import pandas as pd\nfrom src.features import double\n"
        "print('ROWS', len(pd.read_csv('data/raw.csv')), double(1))\n",
        encoding="utf-8",
    )

    trace = DockerTraceRunner(root=root, limits=TraceLimits(total_timeout=120)).run(
        root / "train.py"
    )

    assert trace.ok, trace.error
    assert "ROWS 2 2" in trace.stdout


def test_root_mount_is_still_read_only_and_offline(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "train.py").write_text(
        "import socket\n"
        "def attempt(label, fn):\n"
        "    try:\n"
        "        fn(); print(label, 'ALLOWED')\n"
        "    except Exception as e:\n"
        "        print(label, 'BLOCKED', type(e).__name__)\n"
        "attempt('network', lambda: socket.create_connection(('1.1.1.1', 80), timeout=3))\n"
        "attempt('write-input', lambda: open('/input/pwned.txt', 'w').write('x'))\n"
        "attempt('write-etc', lambda: open('/etc/pwned', 'w').write('x'))\n",
        encoding="utf-8",
    )

    trace = DockerTraceRunner(root=root, limits=TraceLimits(total_timeout=120)).run(
        root / "train.py"
    )

    assert trace.ok, trace.error
    for label in ("network", "write-input", "write-etc"):
        assert f"{label} BLOCKED" in trace.stdout, trace.stdout
    assert not (root / "pwned.txt").exists()
