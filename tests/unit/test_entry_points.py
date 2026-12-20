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


# --- entry points that cannot run without command-line arguments (ADR-035 follow-up) ------

_ARGS = {
    "argparse positional": "ap.add_argument('csv')",
    "argparse required option": "ap.add_argument('--features', required=True)",
    "click argument": "@click.argument('data')",
    "sys.argv": "path = sys.argv[1]",
}


def test_each_way_of_needing_an_argument_is_detected() -> None:
    runner = "from src.model import train_model, load\n{line}\nprint(train_model(load('x.csv')))\n"
    for label, line in _ARGS.items():
        line = line if not line.startswith("@") else "import click\n" + line + "\ndef f(): pass"
        entries = find_entry_points({"src/model.py": LIB, "train.py": runner.format(line=line)})
        assert entries and entries[0].needs_arguments, label


def test_optional_arguments_do_not_count() -> None:
    runner = (
        "import argparse\nfrom src.model import train_model, load\nap = argparse.ArgumentParser()\n"
        "ap.add_argument('--data', default='x.csv')\nap.add_argument('csv', nargs='?')\n"
        "print(train_model(load(ap.parse_args().data)))\n"
    )

    entries = find_entry_points({"src/model.py": LIB, "train.py": runner})

    assert entries[0].needs_arguments == ()


def test_an_entry_point_that_needs_arguments_is_ranked_after_one_that_does_not() -> None:
    plain = "from src.model import train_model, load\nprint(train_model(load('x.csv')))\n"
    needy = "import sys\n" + plain.replace("'x.csv'", "sys.argv[1]")
    files = {"src/model.py": LIB, "train.py": needy, "zz_run.py": plain}

    assert _paths(files) == ["zz_run.py", "train.py"]


def test_the_cli_refuses_when_every_entry_point_needs_arguments(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from app.audit.cli import app

    folder = _folder(
        tmp_path,
        "import sys\nfrom src.model import train_model, load\n"
        "print(train_model(load(sys.argv[1])))\n",
    )

    result = CliRunner().invoke(app, ["audit", str(folder), "--docker"])

    assert result.exit_code != 0 and "train.py needs sys.argv[1]" in result.output


# --- `--docker` without a usable image fails before running anything (serving) -----------


def test_a_missing_sandbox_image_is_an_error_not_a_verdict(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from app.audit import cli, environments

    monkeypatch.setattr(environments, "image_exists", lambda image: False)
    nb = tmp_path / "nb.ipynb"
    nb.write_text("{}", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["audit", str(nb), "--docker", "--no-ask"])

    assert result.exit_code != 0
    assert "docker build -f deploy/trace.Dockerfile" in result.output


def test_no_docker_command_is_an_error(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from typer.testing import CliRunner

    from app.audit import cli, environments

    def missing(image: str) -> bool:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(environments, "image_exists", missing)
    nb = tmp_path / "nb.ipynb"
    nb.write_text("{}", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["audit", str(nb), "--docker", "--no-ask"])

    assert result.exit_code != 0 and "`docker` command was not found" in result.output
