"""Import extraction and the availability check. No Docker."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld import available  # noqa: E402

HAVE = {"numpy", "pandas", "sklearn", "matplotlib", "json", "os"}


def test_a_comment_is_not_an_import() -> None:
    """Parsed with ast, not matched with a regex."""
    assert available.imported_modules("# import torch\nimport numpy\n") == {"numpy"}


def test_a_string_containing_import_is_not_an_import() -> None:
    assert available.imported_modules('s = "import tensorflow"\nimport pandas\n') == {"pandas"}


def test_cell_magics_and_shell_escapes_are_dropped_before_parsing() -> None:
    """They are IPython syntax, not Python, and would make the whole cell unparseable."""
    code = "%matplotlib inline\n!pip install mglearn\nimport seaborn\n"

    assert available.imported_modules(code) == {"seaborn"}


def test_submodule_imports_report_the_top_level_name() -> None:
    code = "from sklearn.model_selection import train_test_split\nimport matplotlib.pyplot as plt\n"

    assert available.imported_modules(code) == {"sklearn", "matplotlib"}


def test_a_relative_import_is_not_a_top_level_module() -> None:
    """`from . import helpers` names nothing a container could be missing."""
    assert available.imported_modules("from . import helpers\n") == set()


def test_unparseable_code_yields_nothing_rather_than_raising() -> None:
    assert available.imported_modules("def broken(:\n") == set()


def test_a_repo_local_helper_is_reported_missing() -> None:
    """The real case: machine-learning-book ch03 imports python_environment_check, a sibling file
    in its repository. Auditing a lone .ipynb cannot satisfy that."""
    code = "import numpy\nfrom python_environment_check import check_packages\n"

    assert available.missing_from_image(code, HAVE) == {"python_environment_check"}


def test_nothing_missing_when_every_import_is_present() -> None:
    assert available.missing_from_image("import numpy, pandas\n", HAVE) == set()


def test_an_empty_listing_accuses_nothing() -> None:
    """Without a listing the question cannot be answered, and a notebook must not be blamed for
    an unanswered question -- that is how a missing matplotlib became eight UNVERIFIABLEs."""
    assert available.missing_from_image("import anything_at_all\n", set()) == set()


def test_check_reports_a_module_that_left_the_image(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = tmp_path / "available.json"
    listing.write_text(json.dumps({"image": "x", "modules": ["numpy", "matplotlib"]}), "utf-8")
    monkeypatch.setattr(available, "LISTING", listing)
    monkeypatch.setattr(available, "from_image", lambda *a, **k: ["numpy"])
    monkeypatch.setattr(sys, "argv", ["available", "--check"])

    assert available.main() == 1
    assert "no longer in the image: matplotlib" in capsys.readouterr().out
