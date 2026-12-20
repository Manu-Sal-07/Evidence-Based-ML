"""ADR-032 eligibility: which GitHub files can be audited with the data beside them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld.github_audit import data_paths, local_modules, resolve, screen  # noqa: E402

OK = """
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
df = pd.read_csv("data/train.csv")
X_train, X_test, y_train, y_test = train_test_split(X, y)
print(accuracy_score(y_test, m.predict(X_test)))
"""


def test_literal_paths_are_collected() -> None:
    assert data_paths("pd.read_csv('a.csv'); np.load(r'b/c.npy')") == (["a.csv", "b/c.npy"], None)


@pytest.mark.parametrize("read", ["pd.read_csv(path)", "pd.read_csv(f'{d}/a.csv')"])
def test_a_read_through_a_variable_cannot_be_resolved(read: str) -> None:
    assert data_paths(f"pd.read_csv('a.csv')\n{read}")[1] == "a data read without a literal path"


def test_no_read_is_its_own_reason() -> None:
    assert data_paths("print(1)") == ([], "reads no data file")


@pytest.mark.parametrize(
    ("file", "data", "expected"),
    [
        ("nb/x.ipynb", "data/a.csv", "nb/data/a.csv"),
        ("x.ipynb", "./a.csv", "a.csv"),
        ("nb/x.ipynb", ".hidden.csv", "nb/.hidden.csv"),
        ("nb/x.ipynb", "../data/a.csv", None),
        ("nb/x.ipynb", "sub/../../a.csv", None),
        ("nb/x.ipynb", "/home/me/a.csv", None),
        ("nb/x.ipynb", "C:\\Users\\me\\a.csv", None),
        ("nb/x.ipynb", "https://x.org/a.csv", None),
    ],
)
def test_paths_resolve_only_inside_the_files_directory(file, data, expected) -> None:
    assert resolve(file, data) == expected


def test_an_eligible_file_lists_its_data() -> None:
    pairs, _, why = screen({"path": "nb/x.ipynb"}, OK)
    assert why is None
    assert pairs == [("data/train.csv", "nb/data/train.csv")]


def test_data_above_the_file_is_excluded_with_its_reason() -> None:
    _, _, why = screen({"path": "nb/x.ipynb"}, OK.replace("data/train.csv", "../train.csv"))
    assert why == "data outside the file's directory"


def test_no_held_out_evaluation_is_excluded() -> None:
    _, _, why = screen({"path": "x.py"}, "import pandas as pd\ndf = pd.read_csv('a.csv')\n")
    assert why == "no held-out evaluation to correct"


TREE = {"nb/x.ipynb": 1, "nb/helpers.py": 1, "nb/pkg/__init__.py": 1, "nb/pkg/a.py": 1,
        "src/model.py": 1, "nb/pkg/data.csv": 1}  # fmt: skip


def test_a_sibling_module_and_package_are_copied_beside_the_code() -> None:
    files, why = local_modules("nb/x.ipynb", ["helpers", "pkg"], TREE)
    assert why is None
    assert sorted(files) == [
        ("helpers.py", "nb/helpers.py"),
        ("pkg/__init__.py", "nb/pkg/__init__.py"),
        ("pkg/a.py", "nb/pkg/a.py"),
    ]


def test_repository_code_above_the_file_cannot_be_mounted() -> None:
    assert (
        local_modules("nb/x.ipynb", ["src"], TREE)[1]
        == "repository code outside the file's directory"
    )


def test_a_name_not_in_the_repository_is_a_missing_library() -> None:
    assert local_modules("nb/x.ipynb", ["shap"], TREE)[1] == "library not in the image: shap"


def test_a_file_at_the_root_copies_its_package() -> None:
    files, why = local_modules("x.py", ["src"], {"x.py": 1, "src/model.py": 1})
    assert why is None and files == [("src/model.py", "src/model.py")]
