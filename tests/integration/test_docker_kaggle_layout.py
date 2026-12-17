"""A Kaggle-shaped notebook runs unmodified in the trace container (ADR-022, amended).

It reads `/kaggle/input/<competition>/train.csv` and writes `/kaggle/working/...` by absolute
path, exactly as on Kaggle; the data sits in `.kaggle-input` beside the notebook. Needs Docker
and the image:
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner

pytestmark = pytest.mark.integration

_CELLS = [
    "import pandas as pd\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "from sklearn.metrics import accuracy_score\n"
    "from sklearn.model_selection import train_test_split",
    "df = pd.read_csv('/kaggle/input/demo-comp/train.csv')\n"
    "X, y = df[['a', 'b']], df['target']\n"
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)",
    "clf = LogisticRegression().fit(X_train, y_train)\n"
    "score = accuracy_score(y_test, clf.predict(X_test))\n"
    "print(f'Accuracy: {score:.4f}')",
    "import os\n"
    "os.makedirs('/kaggle/working/models', exist_ok=True)\n"
    "pd.DataFrame({'id': range(3)}).to_csv('/kaggle/working/submission.csv', index=False)\n"
    "print('wrote', sorted(os.listdir('/kaggle/working')))",
]


@pytest.fixture(scope="module", autouse=True)
def _image_available() -> None:
    probe = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip("trace image not built")


def _notebook(path: Path, sources: list[str] = _CELLS) -> None:
    cells = [
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c}
        for c in sources
    ]
    doc = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(doc), encoding="utf-8")


def _data(case: Path) -> None:
    data = case / ".kaggle-input" / "demo-comp"
    data.mkdir(parents=True)
    rows = ["a,b,target"] + [f"{i % 7},{(i * 3) % 5},{int(i % 7 > 3)}" for i in range(200)]
    (data / "train.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_a_kaggle_notebook_reads_input_and_writes_working_unmodified(tmp_path: Path) -> None:
    _data(tmp_path)
    _notebook(tmp_path / "kaggle.ipynb")

    trace = DockerTraceRunner().run(tmp_path / "kaggle.ipynb")
    try:
        assert trace.ok, trace.error
        assert "wrote ['models', 'submission.csv']" in trace.stdout
        assert trace.claimed_score is not None and trace.claimed_score.metric == "accuracy_score"
        assert any(e.get("call") == "train_test_split" for e in trace.events)
    finally:
        trace.discard_artifacts()


def test_relative_input_and_working_paths_resolve_as_on_kaggle(tmp_path: Path) -> None:
    # Older Kaggle notebooks read `../input/<source>/...` from /kaggle/working. Seven of 16 in
    # ADR-026's sample 2 failed on exactly this before the working directory matched Kaggle's.
    _data(tmp_path)
    cells = [
        _CELLS[0],
        _CELLS[1].replace("'/kaggle/input/", "'../input/"),
        _CELLS[2],
        "import os\npd.DataFrame({'id': [1]}).to_csv('submission.csv', index=False)\n"
        "print('cwd files:', sorted(os.listdir('/kaggle/working')))",
    ]
    _notebook(tmp_path / "old_kaggle.ipynb", cells)

    trace = DockerTraceRunner().run(tmp_path / "old_kaggle.ipynb")
    try:
        assert trace.ok, trace.error
        assert "cwd files: ['submission.csv']" in trace.stdout
        assert trace.claimed_score is not None
    finally:
        trace.discard_artifacts()


def test_a_non_kaggle_notebook_is_unaffected_by_the_dangling_links(tmp_path: Path) -> None:
    (tmp_path / "plain.ipynb").write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "execution_count": None,
                        "metadata": {},
                        "outputs": [],
                        "source": "import os\nprint('kaggle input exists:', "
                        "os.path.exists('/kaggle/input'))",
                    }
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )

    trace = DockerTraceRunner().run(tmp_path / "plain.ipynb")
    try:
        assert trace.ok, trace.error
        assert "kaggle input exists: False" in trace.stdout
    finally:
        trace.discard_artifacts()
