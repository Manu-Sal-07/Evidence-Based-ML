"""A repository's own `app` package coexists with edml's (ADR-035 follow-up).

Runs in a subprocess: merging changes the interpreter's live `app` package.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROBE = """
import sys
from app.audit.trace.repository_app import merge_repository_app
print("MERGED", merge_repository_app(sys.argv[1]))
from app.ml import CATEGORIES
from app.ml.cats import more
from app import create_app
import app.audit.trace.hooks
from app.ml import association
print("OK", CATEGORIES, more(), create_app(), association.__name__)
"""


def _repo(tmp_path: Path) -> Path:
    ml = tmp_path / "repo" / "app" / "ml"
    ml.mkdir(parents=True)
    (tmp_path / "repo" / "app" / "__init__.py").write_text(
        "from .ml import CATEGORIES\n"
        "def create_app():\n    return 'flask-' + str(len(CATEGORIES))\n",
        encoding="utf-8",
    )
    (ml / "__init__.py").write_text("CATEGORIES = ['a', 'b']\n", encoding="utf-8")
    (ml / "cats.py").write_text("def more():\n    return 'cats'\n", encoding="utf-8")
    return tmp_path / "repo"


def _run(tmp_path: Path, root: Path) -> subprocess.CompletedProcess[str]:
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    src = Path(__file__).resolve().parents[2] / "src"
    return subprocess.run(  # noqa: S603 - our own probe
        [sys.executable, "-P", str(probe), str(root)],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": f"{src}{__import__('os').pathsep}{root}", "SYSTEMROOT": "C:\\Windows"},
        check=False,
    )


def test_the_repositorys_app_and_edmls_both_import(tmp_path: Path) -> None:
    done = _run(tmp_path, _repo(tmp_path))

    assert done.returncode == 0, done.stderr
    assert "MERGED ['app', 'app.ml']" in done.stdout
    assert "OK ['a', 'b'] cats flask-2 app.ml.association" in done.stdout


def test_without_an_app_folder_nothing_changes(tmp_path: Path) -> None:
    from app.audit.trace.repository_app import merge_repository_app

    assert merge_repository_app(tmp_path) == []
    assert merge_repository_app(None) == []
