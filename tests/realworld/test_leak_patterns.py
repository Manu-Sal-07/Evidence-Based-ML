"""Static leak patterns (ADR-030): each pattern fires on its leak and not on the correct version."""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld.leak_patterns import code_of, first_split, scan  # noqa: E402

HEAD = """
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
"""


def _scan(body: str):
    return scan(code_of(textwrap.dedent(HEAD + body), notebook=False))


def test_a_file_without_a_model_library_does_not_qualify() -> None:
    assert not scan("import pandas as pd\ndf = pd.read_csv('a.csv')\nprint(df.score())").qualifies


def test_a_clean_pipeline_qualifies_with_no_leak() -> None:
    found = _scan(
        """
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y)
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
        print(accuracy_score(y_test, model.predict(X_test)))
        """
    )
    assert found.qualifies and found.leaks == frozenset()
    assert {"pipeline", "stratify"} <= found.practices


@pytest.mark.parametrize(
    ("leaky", "body"),
    [
        (
            True,
            "Xs, ys = SMOTE().fit_resample(X, y)\nXtr, Xte, ytr, yte = train_test_split(Xs, ys)",
        ),
        (
            False,
            "Xtr, Xte, ytr, yte = train_test_split(X, y)\nXs, ys = SMOTE().fit_resample(Xtr, ytr)",
        ),
    ],
)
def test_resampling_before_the_split(leaky: bool, body: str) -> None:
    found = _scan(
        body + "\nm = LogisticRegression().fit(Xtr, ytr)\naccuracy_score(yte, m.predict(Xte))"
    )
    assert ("RESAMPLE_BEFORE_SPLIT" in found.leaks) is leaky


@pytest.mark.parametrize(
    ("leaky", "body"),
    [
        (
            True,
            "X = SelectKBest(k=5).fit_transform(X, y)\nXtr, Xte, ytr, yte = train_test_split(X, y)",
        ),
        (
            False,
            "Xtr, Xte, ytr, yte = train_test_split(X, y)\nsel = SelectKBest(k=5).fit(Xtr, ytr)",
        ),
    ],
)
def test_a_supervised_step_before_the_split(leaky: bool, body: str) -> None:
    found = _scan(
        body + "\nm = LogisticRegression().fit(Xtr, ytr)\naccuracy_score(yte, m.predict(Xte))"
    )
    assert ("SUPERVISED_STEP_BEFORE_SPLIT" in found.leaks) is leaky


@pytest.mark.parametrize(
    ("leaky", "body"),
    [
        (
            True,
            "X = StandardScaler().fit_transform(X)\nXtr, Xte, ytr, yte = train_test_split(X, y)",
        ),
        (
            False,
            "Xtr, Xte, ytr, yte = train_test_split(X, y)\n"
            "Xtr = StandardScaler().fit_transform(Xtr)",
        ),
    ],
)
def test_an_unsupervised_step_before_the_split(leaky: bool, body: str) -> None:
    found = _scan(
        body + "\nm = LogisticRegression().fit(Xtr, ytr)\naccuracy_score(yte, m.predict(Xte))"
    )
    assert ("UNSUPERVISED_STEP_BEFORE_SPLIT" in found.leaks) is leaky


@pytest.mark.parametrize(
    ("leaky", "fit"),
    [
        (True, "m.fit(X_train, y_train, eval_set=[(X_test, y_test)], early_stopping_rounds=50)"),
        (False, "m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], early_stopping_rounds=50)"),
    ],
)
def test_the_test_set_used_for_early_stopping(leaky: bool, fit: str) -> None:
    found = _scan(
        "from xgboost import XGBClassifier\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        f"m = XGBClassifier()\n{fit}\naccuracy_score(y_test, m.predict(X_test))"
    )
    assert ("TEST_SET_IN_TRAINING" in found.leaks) is leaky


def test_a_search_fitted_on_the_test_partition() -> None:
    found = _scan(
        "from sklearn.model_selection import GridSearchCV\n"
        "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        "g = GridSearchCV(LogisticRegression(), {'C': [1, 10]})\n"
        "g.fit(X_test, y_test)\naccuracy_score(y_test, g.predict(X_test))"
    )
    assert "TEST_SET_IN_TRAINING" in found.leaks


def test_scoring_without_any_holdout() -> None:
    found = _scan("m = LogisticRegression().fit(X, y)\nprint(accuracy_score(y, m.predict(X)))")
    assert "NO_HOLDOUT" in found.leaks


def test_a_strings_split_is_not_the_data_split() -> None:
    code = "names = 'a,b'.split(',')\ncols = df['c'].str.split('-')\nXtr, Xte = train_test_split(X)"
    assert first_split(code) == code.index("train_test_split")


def test_comments_and_markdown_are_not_code() -> None:
    nb = {
        "cells": [
            {"cell_type": "markdown", "source": ["SMOTE().fit_resample(X, y) is a leak"]},
            {
                "cell_type": "code",
                "source": [
                    "# Xs, ys = SMOTE().fit_resample(X, y)\n",
                    "from sklearn.linear_model import LogisticRegression\n",
                    "from sklearn.metrics import accuracy_score\n",
                    "from sklearn.model_selection import train_test_split\n",
                    "Xtr, Xte, ytr, yte = train_test_split(X, y)\n",
                    "m = LogisticRegression().fit(Xtr, ytr)\n",
                    "accuracy_score(yte, m.predict(Xte))\n",
                ],
            },
        ]
    }
    found = scan(code_of(json.dumps(nb), notebook=True))
    assert found.qualifies and found.leaks == frozenset()
