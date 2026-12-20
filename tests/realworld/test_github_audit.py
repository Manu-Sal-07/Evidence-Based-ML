"""ADR-032 eligibility: which GitHub files can be audited with the data beside them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld.github_audit import data_paths, resolve, screen  # noqa: E402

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
    pairs, why = screen({"path": "nb/x.ipynb"}, OK)
    assert why is None
    assert pairs == [("data/train.csv", "nb/data/train.csv")]


def test_data_above_the_file_is_excluded_with_its_reason() -> None:
    _, why = screen({"path": "nb/x.ipynb"}, OK.replace("data/train.csv", "../train.csv"))
    assert why == "data outside the file's directory"


def test_no_held_out_evaluation_is_excluded() -> None:
    _, why = screen({"path": "x.py"}, "import pandas as pd\ndf = pd.read_csv('a.csv')\n")
    assert why == "no held-out evaluation to correct"
