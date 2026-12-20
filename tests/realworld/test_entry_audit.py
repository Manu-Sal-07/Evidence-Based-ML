"""ADR-034: which file is a repository's entry point, and what counts against its eligibility."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld.entry_audit import choose, is_candidate, own_modules, snapshot_bytes  # noqa: E402

PIPELINE = """
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
df = pd.read_csv(cfg["data_path"])
X_train, X_test, y_train, y_test = train_test_split(X, y)
m = LogisticRegression().fit(X_train, y_train)
print(accuracy_score(y_test, m.predict(X_test)))
"""


def test_a_pipeline_reading_a_config_path_is_a_candidate() -> None:
    assert is_candidate(PIPELINE)


def test_a_module_that_reads_no_data_is_not_an_entry_point() -> None:
    assert not is_candidate(PIPELINE.replace('df = pd.read_csv(cfg["data_path"])\n', ""))


def test_the_rule_prefers_name_then_length_then_alphabet() -> None:
    assert choose(["src/eval.py", "scripts/train_model.py", "main.py"]) == "scripts/train_model.py"
    assert choose(["main.py", "src/main.py"]) == "main.py"
    assert choose(["b.py", "a.py"]) == "a.py"
    assert choose([]) is None


def test_the_snapshot_size_ignores_what_the_snapshot_leaves_out() -> None:
    tree = {"data/a.csv": 100, ".git/objects/x": 10**9, "node_modules/y.js": 10**9, ".env": 5}
    assert snapshot_bytes(tree) == 100


def test_the_repositorys_own_packages_are_not_missing_libraries() -> None:
    assert {"src", "features", "utils"} <= own_modules({"src/features.py": 1, "utils.py": 1})
