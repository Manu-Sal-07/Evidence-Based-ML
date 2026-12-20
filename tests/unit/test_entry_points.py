"""ADR-035: the file that runs a pipeline, when the training lives in another module."""

from __future__ import annotations

import json

from app.audit.entry_points import find_entry_points

LIB = """
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd

def load(path):
    return pd.read_csv(path)

def train_model(df):
    X_tr, X_te, y_tr, y_te = train_test_split(df[["a"]], df["y"])
    m = LogisticRegression().fit(X_tr, y_tr)
    return {"accuracy": accuracy_score(y_te, m.predict(X_te))}
"""


def _nb(code: str) -> str:
    return json.dumps({"cells": [{"cell_type": "code", "source": code}]})


def _paths(files: dict[str, str]) -> list[str]:
    return [e.path for e in find_entry_points(files)]


def test_a_library_module_is_not_an_entry_point_but_its_caller_is() -> None:
    files = {
        "src/model.py": LIB,
        "scripts/run_training.py": (
            "from src.model import load, train_model\n"
            "if __name__ == '__main__':\n    print(train_model(load('data/x.csv')))\n"
        ),
    }

    entries = find_entry_points(files)

    assert [e.path for e in entries] == ["scripts/run_training.py"]
    assert entries[0].trains_via == "calls train_model()"
    assert "src/model.py" in entries[0].reaches


def test_a_notebook_importing_a_shared_module_is_found() -> None:
    files = {"src/common.py": LIB, "notebooks/02_lr.ipynb": _nb(
        "import sys; sys.path.append('..')\nfrom src.common import *\n"
        "res = train_model(load('../data/x.csv'))\nres"
    )}  # fmt: skip

    assert _paths(files) == ["notebooks/02_lr.ipynb"]


def test_a_chain_through_main_and_a_class_method_is_followed() -> None:
    files = {
        "pkg/engine.py": LIB
        + "\nclass Engine:\n    def run(self):\n        return train_model(load('d.csv'))\n",
        "main.py": "from pkg.engine import Engine\n\ndef main():\n    Engine().run()\n\n"
        "if __name__ == '__main__':\n    main()\n",
    }  # fmt: skip

    assert _paths(files) == ["main.py"]


def test_a_relative_import_inside_a_package_resolves() -> None:
    files = {
        "app/model.py": LIB,
        "app/train.py": "from .model import train_model, load\nprint(train_model(load('x.csv')))\n",
    }

    assert _paths(files) == ["app/train.py"]


def test_a_web_app_that_only_trains_inside_an_endpoint_is_not_an_entry_point() -> None:
    files = {
        "core.py": LIB,
        "web/main.py": (
            "from fastapi import FastAPI\nfrom core import train_model, load\napp = FastAPI()\n"
            "@app.post('/train')\ndef train_endpoint():\n    return train_model(load('x.csv'))\n"
        ),
    }

    assert _paths(files) == []


def test_a_single_file_pipeline_is_still_found_and_tests_are_skipped() -> None:
    single = LIB + "\nprint(train_model(load('x.csv')))\n"
    files = {"analysis.py": single, "tests/test_model.py": single}

    assert [e.trains_via for e in find_entry_points(files)] == ["calls train_model()"]
    assert _paths(files) == ["analysis.py"]


def test_a_caller_that_never_evaluates_is_not_an_entry_point() -> None:
    files = {
        "m.py": "from sklearn.linear_model import LinearRegression\nimport pandas as pd\n"
        "def fit_it():\n    return LinearRegression().fit(pd.read_csv('x.csv')[['a']], [1])\n",
        "go.py": "from m import fit_it\nfit_it()\n",
    }

    assert _paths(files) == []


def test_ranking_follows_adr_034s_rule() -> None:
    runner = "from src.model import train_model, load\nprint(train_model(load('x.csv')))\n"
    files = {"src/model.py": LIB, "zz.py": runner, "scripts/train.py": runner, "main.py": runner}

    assert _paths(files) == ["scripts/train.py", "main.py", "zz.py"]


def test_unparseable_files_are_ignored_not_fatal() -> None:
    assert _paths({"broken.py": "def (:", "nb.ipynb": "not json"}) == []


# --- `edml audit FOLDER --docker` ---------------------------------------------------------


def _folder(tmp_path, runner: str | None):  # type: ignore[no-untyped-def]
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "model.py").write_text(LIB, encoding="utf-8")
    if runner is not None:
        (tmp_path / "train.py").write_text(runner, encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "train_x.py").write_text(runner or "", encoding="utf-8")
    return tmp_path


def test_a_folder_needs_docker(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from app.audit.cli import app

    result = CliRunner().invoke(app, ["audit", str(_folder(tmp_path, None))])

    assert result.exit_code != 0 and "needs --docker" in result.output


def test_a_folder_with_no_entry_point_says_why(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from app.audit.cli import app

    result = CliRunner().invoke(app, ["audit", str(_folder(tmp_path, None)), "--docker"])

    assert result.exit_code != 0 and "no file in" in result.output


def test_a_folder_audits_the_entry_point_with_the_folder_as_root(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from app.audit import cli

    seen = {}
    monkeypatch.setattr(
        cli, "_runners", lambda docker, root: seen.update(root=root) or (None, None)
    )

    def stop(path, **_):  # type: ignore[no-untyped-def]
        seen["path"] = path
        raise SystemExit(0)

    monkeypatch.setattr(cli, "run_audit", stop)
    folder = _folder(
        tmp_path, "from src.model import train_model, load\nprint(train_model(load('d.csv')))\n"
    )

    result = CliRunner().invoke(cli.app, ["audit", str(folder), "--docker"])

    assert seen == {"root": folder, "path": folder / "train.py"}, result.output
    assert "auditing train.py (calls train_model()" in result.output
