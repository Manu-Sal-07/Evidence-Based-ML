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


def test_the_probe_covers_namespace_packages() -> None:
    """A namespace package is importable and `pkgutil.iter_modules()` does not list it.

    The first version of this probe reported `mpl_toolkits` missing from an image where
    `import mpl_toolkits.mplot3d` works -- matplotlib ships it as a namespace package. The
    probe then accused the notebook of needing something the image has, which is the exact
    failure `available.py` exists to prevent, arriving through the module meant to prevent
    it. Verified in a real container: 281 modules before the fix, 282 after, the difference
    being `mpl_toolkits`.
    """
    assert "sys.path" in available.PROBE, "namespace packages are only visible on sys.path"
    assert "isdir" in available.PROBE, "a namespace package is a directory with no __init__.py"


def test_the_probe_emits_only_valid_identifiers() -> None:
    """Scanning sys.path directories also sees `.dist-info` and `.libs`, which no import
    statement can name. An unimportable entry in the listing would make a real missing
    module look present."""
    assert "isidentifier" in available.PROBE


def test_the_committed_listing_is_plausible() -> None:
    """A listing that lost its contents would make every notebook look auditable."""
    modules = available.load()
    if not modules:
        pytest.skip("no available.json committed; --regenerate needs Docker")
    assert len(modules) > 100, f"only {len(modules)} modules; the probe probably failed"
    for expected in ("sklearn", "pandas", "numpy", "matplotlib", "seaborn", "mpl_toolkits"):
        assert expected in modules, f"the image installs {expected} but the listing omits it"


def test_a_backslash_continued_shell_escape_is_dropped_whole() -> None:
    """The real cell (ravi20076's Kaggle notebook): only the first line starts with `!`."""
    code = (
        "! python -m pip install --no-index \\\n"
        "--find-links=/kaggle/input/packageinstallation \\\n"
        "-r /kaggle/input/packageinstallation/requirements.txt -q;\n"
        "import xgboost as xgb, lightgbm as lgb, catboost as cb\n"
    )

    assert available.imported_modules(code) == {"xgboost", "lightgbm", "catboost"}


def test_one_unparseable_line_does_not_hide_every_import() -> None:
    """The bug: any SyntaxError returned set(), which `missing_from_image` read as "nothing
    missing", so a CatBoost notebook passed the availability check unexamined."""
    code = "import catboost\nfrom optuna.samplers import TPESampler\nx = = 1\nimport numpy as np\n"

    assert available.imported_modules(code) == {"catboost", "optuna", "numpy"}
    assert available.missing_from_image(code, HAVE) == {"catboost", "optuna"}


def test_the_fallback_reads_a_parenthesised_from_import_by_its_module() -> None:
    code = "from sklearn.metrics import (\n    accuracy_score,\n)\nx = = 1\n"

    assert available.imported_modules(code) == {"sklearn"}
