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


# --- ADR-031: the leaks a textbook scan misses -------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "scaler.fit_transform(X_test)",
        "model.fit(X_test, y_test)",
        "sm.fit_resample(x_test, y_test)",
    ],
)
def test_fitting_on_the_test_set_is_found(line: str) -> None:
    found = _scan(
        f"X_train, X_test, y_train, y_test = train_test_split(X, y)\n{line}\n"
        "m = LogisticRegression().fit(X_train, y_train)\n"
        "print(accuracy_score(y_test, m.predict(X_test)))"
    )
    assert "FIT_ON_TEST" in found.leaks


def test_transforming_the_test_set_is_not_fitting_on_it() -> None:
    found = _scan(
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        m = LogisticRegression().fit(X_train, y_train)
        print(accuracy_score(y_test, m.predict(X_test)))
        """
    )
    assert "FIT_ON_TEST" not in found.leaks


def test_a_random_split_on_dated_data_is_found() -> None:
    found = _scan(
        """
        df['date'] = pd.to_datetime(df['date'])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
        m = LogisticRegression().fit(X_train, y_train)
        print(accuracy_score(y_test, m.predict(X_test)))
        """
    )
    assert "RANDOM_SPLIT_ON_TIME_DATA" in found.leaks


@pytest.mark.parametrize(
    "split",
    [
        "train_test_split(X, y, shuffle=False)",
        "TimeSeriesSplit(n_splits=5)",
    ],
)
def test_an_ordered_split_on_dated_data_is_not_flagged(split: str) -> None:
    found = _scan(
        f"df['d'] = pd.to_datetime(df['d'])\nsplits = {split}\n"
        "m = LogisticRegression().fit(X, y)\nprint(accuracy_score(y, m.predict(X)))"
    )
    assert "RANDOM_SPLIT_ON_TIME_DATA" not in found.leaks


def test_a_random_split_without_dates_is_not_time_data() -> None:
    found = _scan(
        "X_train, X_test, y_train, y_test = train_test_split(X, y)\n"
        "m = LogisticRegression().fit(X_train, y_train)\n"
        "print(accuracy_score(y_test, m.predict(X_test)))"
    )
    assert "RANDOM_SPLIT_ON_TIME_DATA" not in found.leaks


SELECT = """
X_train, X_test, y_train, y_test = train_test_split(X, y)
best_score, best_model = 0, None
for model in models:
    model.fit(X_train, y_train)
    score = accuracy_score(y_test, model.predict(X_test))
    if score > best_score:
        best_score, best_model = score, model
print(best_score)
"""


def test_choosing_the_model_by_its_test_score_is_found() -> None:
    assert "SELECT_ON_TEST" in _scan(SELECT).leaks


def test_choosing_on_a_validation_set_is_not_selection_on_test() -> None:
    body = SELECT.replace("X_test", "X_val").replace("y_test", "y_val")
    assert "SELECT_ON_TEST" not in _scan(body).leaks


def test_a_loop_that_only_reports_test_scores_is_not_selection() -> None:
    body = """
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    for model in models:
        model.fit(X_train, y_train)
        print(accuracy_score(y_test, model.predict(X_test)))
    """
    assert "SELECT_ON_TEST" not in _scan(body).leaks


def test_a_threshold_tuned_on_the_test_set_is_found() -> None:
    found = _scan(
        """
        from sklearn.metrics import precision_recall_curve
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        m = LogisticRegression().fit(X_train, y_train)
        p, r, t = precision_recall_curve(y_test, m.predict_proba(X_test)[:, 1])
        best = t[np.argmax(2 * p * r / (p + r))]
        print(accuracy_score(y_test, m.predict_proba(X_test)[:, 1] > best))
        """
    )
    assert "THRESHOLD_ON_TEST" in found.leaks


def test_a_curve_drawn_on_the_test_set_is_not_threshold_tuning() -> None:
    found = _scan(
        """
        from sklearn.metrics import roc_curve
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        m = LogisticRegression().fit(X_train, y_train)
        fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
        plt.plot(fpr, tpr)
        print(accuracy_score(y_test, m.predict(X_test)))
        """
    )
    assert "THRESHOLD_ON_TEST" not in found.leaks
