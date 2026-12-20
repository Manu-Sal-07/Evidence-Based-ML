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


# --- ADR-034 found these: a repository's own `app/`, and its own estimator classes ----------

_TRAIN = (
    "import pandas as pd\n"
    "from sklearn.model_selection import train_test_split\n"
    "from sklearn.metrics import accuracy_score\n"
    "from {module} import Wrapped\n"
    "df = pd.read_csv('data/cls.csv')\n"
    "X, y = df[['a', 'b']], df['y']\n"
    "X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)\n"
    "m = Wrapped().fit(X_tr, y_tr)\n"
    "print('ACC', accuracy_score(y_te, m.predict(X_te)))\n"
)
_WRAPPED = (
    "from sklearn.base import BaseEstimator, ClassifierMixin\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "class Wrapped(BaseEstimator, ClassifierMixin):\n"
    "    def fit(self, X, y):\n"
    "        self.m_ = LogisticRegression().fit(X, y)\n"
    "        self.classes_ = self.m_.classes_\n"
    "        return self\n"
    "    def predict(self, X):\n"
    "        return self.m_.predict(X)\n"
)


def _classification_repo(tmp_path: Path) -> Path:
    import numpy as np

    root = _repo(tmp_path)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=300), rng.normal(size=300)
    rows = "\n".join(f"{x:.4f},{z:.4f},{int(x + 0.5 * z > 0)}" for x, z in zip(a, b, strict=True))
    (root / "data" / "cls.csv").write_text("a,b,y\n" + rows + "\n", encoding="utf-8")
    (root / "src" / "models.py").write_text(_WRAPPED, encoding="utf-8")
    return root


def test_a_repository_with_its_own_app_package_still_traces(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "app").mkdir()
    (root / "app" / "__init__.py").write_text("", encoding="utf-8")  # e.g. a Flask app
    (root / "train.py").write_text("print('SCRIPT RAN')\n", encoding="utf-8")
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell("print('NOTEBOOK RAN')")]
    nbformat.write(nb, str(root / "eda.ipynb"))
    runner = DockerTraceRunner(root=root, limits=TraceLimits(total_timeout=120))

    script, notebook = runner.run(root / "train.py"), runner.run(root / "eda.ipynb")

    assert script.ok, script.error
    assert "SCRIPT RAN" in script.stdout
    assert notebook.ok, notebook.error
    assert "NOTEBOOK RAN" in notebook.stdout


@pytest.mark.parametrize(
    ("entry", "module"), [("train.py", "src.models"), ("src/train.py", "models")]
)
def test_a_repository_defined_estimator_is_replayed(
    tmp_path: Path, entry: str, module: str
) -> None:
    from app.audit.api import run_audit
    from app.audit.environments import DockerEnvironments

    root = _classification_repo(tmp_path)
    script = root / entry
    script.write_text(_TRAIN.format(module=module), encoding="utf-8")
    environments = DockerEnvironments(limits=TraceLimits(total_timeout=180), root=root)

    result = run_audit(script, repeats=2, trace_runner=environments, analysis_runner=environments)

    assert result.replay.status == "reproduced", result.replay.reason


# --- a repository's own `app` package, and the optional pandas formats (ADR-035 follow-ups) --


def test_a_repositorys_own_app_package_is_imported_traced_and_replayed(tmp_path: Path) -> None:
    from app.audit.api import run_audit
    from app.audit.environments import DockerEnvironments

    root = _classification_repo(tmp_path)
    ml = root / "app" / "ml"
    ml.mkdir(parents=True)
    (root / "app" / "__init__.py").write_text("", encoding="utf-8")
    (ml / "__init__.py").write_text("CATEGORIES = ['a', 'b']\n", encoding="utf-8")
    (ml / "models.py").write_text(_WRAPPED, encoding="utf-8")
    script = root / "train.py"
    script.write_text(
        "from app.ml import CATEGORIES\nassert CATEGORIES == ['a', 'b']\n"
        + _TRAIN.format(module="app.ml.models"),
        encoding="utf-8",
    )
    environments = DockerEnvironments(limits=TraceLimits(total_timeout=180), root=root)

    result = run_audit(script, repeats=2, trace_runner=environments, analysis_runner=environments)

    assert result.replay.status == "reproduced", result.replay.reason


def test_excel_parquet_and_markdown_work_in_both_images(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    (root / "train.py").write_text(
        "import pandas as pd\n"
        "df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})\n"
        "df.to_excel('/tmp/x.xlsx', index=False)\n"
        "df.to_parquet('/tmp/x.parquet', engine='fastparquet')\n"
        "print('XLSX', pd.read_excel('/tmp/x.xlsx').shape)\n"
        "print('PARQUET', pd.read_parquet('/tmp/x.parquet', engine='fastparquet').shape)\n"
        "print(df.to_markdown())\n",
        encoding="utf-8",
    )
    for image in ("evidence-driven-ml-trace:dev", "evidence-driven-ml-trace:legacy"):
        trace = DockerTraceRunner(
            image=image, root=root, limits=TraceLimits(total_timeout=120)
        ).run(root / "train.py")

        assert trace.ok, (image, trace.error)
        assert "XLSX (2, 2)" in trace.stdout and "PARQUET (2, 2)" in trace.stdout, image
        assert "|   a |" in trace.stdout, image
