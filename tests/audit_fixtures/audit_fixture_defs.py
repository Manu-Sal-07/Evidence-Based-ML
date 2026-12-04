"""The six golden fixtures for the audit MVP (`02 transition MVP plan.md`, Week 0).

Each fixture is a realistic, self-contained notebook that generates its own
data from a fixed seed (no downloads, so the suite is hermetic) and prints one
claimed score. Every fixture has a **corrected** evaluation: the same model on
the same data with exactly the planted problem removed. The corrected score is
the ground truth the Week-3 gate measures the tool against ("corrected score
within 0.02 of the known true value").

Ground truth is by construction, not by opinion: it is computed by running the
corrected cells, never typed in. `build_audit_fixtures.py` does that and writes
`truth.json`; `test_audit_fixtures.py` re-derives it and fails on drift.

The corrected protocol is the one the tool itself will use in Week 3:
5-fold, repeated 5 times with paired seeds, ROC AUC. Two fixtures need a
different *split* by nature of the bug (grouped, time-ordered); they still use
the same model and metric.

**One deliberate departure from the plan's wording.** The plan lists "scaler
before split". A scaler fitted on all rows leaks almost nothing (measured
drop ~0.00), so a fixture built on it could never be CONFIRMED and the
Week-3 gate would be unpassable by construction. `fit_before_split` fits the
scaler *and* a univariate feature selector on all rows of a wide, small
dataset, which is the case where fitting before the split really inflates a
score.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass


def _src(text: str) -> str:
    return textwrap.dedent(text).strip("\n") + "\n"


@dataclass(frozen=True)
class Fixture:
    name: str
    #: What is planted. `None` for the clean notebook.
    bug: str | None
    #: The intervention the tool should use to confirm it (plan: Checks table).
    expected_intervention: str | None
    description: str
    #: Cells shared by the notebook and its corrected twin: imports and data.
    setup_cells: tuple[str, ...]
    #: The cells a user would write to evaluate the model (contains the bug).
    evaluation_cells: tuple[str, ...]
    #: Code that sets `TRUE_SCORE` with the problem removed. Runs after setup.
    corrected_code: str
    #: A buggy notebook must claim at least this much more than the truth.
    min_inflation: float = 0.0


_RCV = "RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)"

CLEAN = Fixture(
    name="clean",
    bug=None,
    expected_intervention=None,
    description="Scaler and model inside one pipeline, cross-validated. Nothing is wrong.",
    setup_cells=(
        _src(
            """
            import numpy as np
            import pandas as pd
            from sklearn.datasets import make_classification
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import (
                RepeatedStratifiedKFold,
                StratifiedKFold,
                cross_val_score,
            )
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            """
        ),
        _src(
            """
            X, y = make_classification(
                n_samples=1000, n_features=10, n_informative=5, n_redundant=2,
                flip_y=0.05, class_sep=0.8, random_state=0,
            )
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
            df["churned"] = y
            features = [c for c in df.columns if c != "churned"]
            """
        ),
    ),
    evaluation_cells=(
        _src(
            """
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(model, df[features], df["churned"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    ),
    corrected_code=_src(
        f"""
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        rcv = {_RCV}
        TRUE_SCORE = cross_val_score(
            model, df[features], df["churned"], cv=rcv, scoring="roc_auc"
        ).mean()
        """
    ),
)

FIT_BEFORE_SPLIT = Fixture(
    name="fit_before_split",
    bug="FIT_BEFORE_SPLIT",
    expected_intervention="MOVE_TRANSFORMERS_INTO_FOLDS",
    description=(
        "Scaler and SelectKBest are fitted on all rows, then the data is split. "
        "300 rows, 300 features, 5 informative: selection sees the test labels."
    ),
    setup_cells=(
        _src(
            """
            import numpy as np
            import pandas as pd
            from sklearn.datasets import make_classification
            from sklearn.feature_selection import SelectKBest, f_classif
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import (
                RepeatedStratifiedKFold,
                cross_val_score,
                train_test_split,
            )
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            """
        ),
        _src(
            """
            X, y = make_classification(
                n_samples=300, n_features=300, n_informative=5, n_redundant=0,
                class_sep=0.6, random_state=1,
            )
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(300)])
            df["churned"] = y
            features = [c for c in df.columns if c != "churned"]
            """
        ),
    ),
    evaluation_cells=(
        _src(
            """
            X_scaled = StandardScaler().fit_transform(df[features])
            X_selected = SelectKBest(f_classif, k=20).fit_transform(X_scaled, df["churned"])
            """
        ),
        _src(
            """
            X_train, X_test, y_train, y_test = train_test_split(
                X_selected, df["churned"], test_size=0.3, random_state=0, stratify=df["churned"]
            )
            clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
            score = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    ),
    corrected_code=_src(
        f"""
        model = make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)
        )
        rcv = {_RCV}
        TRUE_SCORE = cross_val_score(
            model, df[features], df["churned"], cv=rcv, scoring="roc_auc"
        ).mean()
        """
    ),
    min_inflation=0.10,
)

SMOTE_BEFORE_SPLIT = Fixture(
    name="smote_before_split",
    bug="RESAMPLE_BEFORE_SPLIT",
    expected_intervention="MOVE_RESAMPLING_INTO_FOLDS",
    description=(
        "SMOTE runs on the whole dataset, then the data is split: synthetic "
        "points interpolated from training positives land in the test set."
    ),
    setup_cells=(
        _src(
            """
            import numpy as np
            import pandas as pd
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
            from sklearn.datasets import make_classification
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import (
                RepeatedStratifiedKFold,
                cross_val_score,
                train_test_split,
            )
            """
        ),
        _src(
            """
            X, y = make_classification(
                n_samples=2000, n_features=10, n_informative=3, n_redundant=0,
                weights=[0.95, 0.05], flip_y=0.02, class_sep=0.5, random_state=2,
            )
            df = pd.DataFrame(X, columns=[f"f{i}" for i in range(10)])
            df["fraud"] = y
            features = [c for c in df.columns if c != "fraud"]
            """
        ),
    ),
    evaluation_cells=(
        _src(
            """
            X_res, y_res = SMOTE(random_state=0).fit_resample(df[features], df["fraud"])
            """
        ),
        _src(
            """
            X_train, X_test, y_train, y_test = train_test_split(
                X_res, y_res, test_size=0.3, random_state=0, stratify=y_res
            )
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            clf.fit(X_train, y_train)
            score = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    ),
    corrected_code=_src(
        f"""
        model = ImbPipeline([
            ("smote", SMOTE(random_state=0)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)),
        ])
        rcv = {_RCV}
        TRUE_SCORE = cross_val_score(
            model, df[features], df["fraud"], cv=rcv, scoring="roc_auc"
        ).mean()
        """
    ),
    min_inflation=0.10,
)

ENTITY_OVERLAP = Fixture(
    name="entity_overlap",
    bug="ENTITY_OVERLAP",
    expected_intervention="GROUP_SPLIT",
    description=(
        "150 customers, 12 rows each. A random row-level split puts the same "
        "customer in train and test; the forest memorises customers."
    ),
    setup_cells=(
        _src(
            """
            import numpy as np
            import pandas as pd
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import GroupKFold, KFold, cross_val_score
            from sklearn.metrics import roc_auc_score
            """
        ),
        _src(
            """
            rng = np.random.default_rng(3)
            n_customers, rows_per_customer = 150, 12
            customer_id = np.repeat(np.arange(n_customers), rows_per_customer)
            attrs = rng.normal(size=(n_customers, 4))
            latent = 0.8 * attrs[:, 0] + 1.5 * rng.normal(size=n_customers)
            p_churn = 1 / (1 + np.exp(-2 * latent))
            df = pd.DataFrame({"customer_id": customer_id})
            for i in range(4):
                df[f"attr{i}"] = attrs[customer_id, i]
            df["usage"] = rng.normal(size=len(df))
            df["churned"] = (rng.random(len(df)) < p_churn[customer_id]).astype(int)
            features = [c for c in df.columns if c not in ("customer_id", "churned")]
            """
        ),
    ),
    evaluation_cells=(
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = KFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(clf, df[features], df["churned"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    ),
    corrected_code=_src(
        """
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        _scores = []
        for _seed in range(5):
            _cv = GroupKFold(n_splits=5, shuffle=True, random_state=_seed)
            _scores.extend(
                cross_val_score(
                    clf, df[features], df["churned"], cv=_cv,
                    groups=df["customer_id"], scoring="roc_auc",
                )
            )
        TRUE_SCORE = float(np.mean(_scores))
        """
    ),
    min_inflation=0.10,
)

TIME_LEAK = Fixture(
    name="time_leak",
    bug="TIME_ORDER_VIOLATED",
    expected_intervention="TIME_SPLIT",
    description=(
        "900 daily rows whose label follows slow regimes. A shuffled split lets "
        "the model interpolate between neighbouring days; a time split cannot."
    ),
    setup_cells=(
        _src(
            """
            import numpy as np
            import pandas as pd
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import (
                StratifiedKFold,
                TimeSeriesSplit,
                cross_val_score,
            )
            """
        ),
        _src(
            """
            rng = np.random.default_rng(4)
            n_days = 900
            dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
            regime = np.zeros(n_days, dtype=int)
            day = 0
            state = 0
            while day < n_days:
                length = int(rng.integers(45, 90))
                regime[day : day + length] = state
                state = 1 - state
                day += length
            p_event = np.where(regime == 1, 0.9, 0.1)
            df = pd.DataFrame({"event_date": dates})
            df["day_number"] = np.arange(n_days)
            for i in range(3):
                df[f"signal{i}"] = rng.normal(size=n_days) + 0.2 * regime * (i == 0)
            df["converted"] = (rng.random(n_days) < p_event).astype(int)
            features = ["day_number", "signal0", "signal1", "signal2"]
            """
        ),
    ),
    evaluation_cells=(
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(clf, df[features], df["converted"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    ),
    corrected_code=_src(
        """
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        _ordered = df.sort_values("event_date")
        TRUE_SCORE = float(
            cross_val_score(
                clf, _ordered[features], _ordered["converted"],
                cv=TimeSeriesSplit(n_splits=5), scoring="roc_auc",
            ).mean()
        )
        """
    ),
    min_inflation=0.10,
)

POST_OUTCOME_COLUMN = Fixture(
    name="post_outcome_column",
    bug="POST_OUTCOME_COLUMN",
    expected_intervention="DROP_COLUMN",
    description=(
        "`retention_offer_minutes` is recorded by the retention team after a "
        "customer has already given notice: it exists only because of the label."
    ),
    setup_cells=(
        _src(
            """
            import numpy as np
            import pandas as pd
            from sklearn.datasets import make_classification
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import (
                RepeatedStratifiedKFold,
                StratifiedKFold,
                cross_val_score,
            )
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            """
        ),
        _src(
            """
            X, y = make_classification(
                n_samples=1000, n_features=8, n_informative=4, n_redundant=0,
                flip_y=0.05, class_sep=0.6, random_state=5,
            )
            rng = np.random.default_rng(5)
            df = pd.DataFrame(X, columns=[f"usage_f{i}" for i in range(8)])
            df["retention_offer_minutes"] = np.where(
                y == 1, rng.gamma(4.0, 2.0, size=len(y)), rng.gamma(0.7, 2.0, size=len(y))
            )
            df["churned"] = y
            features = [c for c in df.columns if c != "churned"]
            """
        ),
    ),
    evaluation_cells=(
        _src(
            """
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(model, df[features], df["churned"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    ),
    corrected_code=_src(
        f"""
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        _kept = [c for c in features if c != "retention_offer_minutes"]
        rcv = {_RCV}
        TRUE_SCORE = cross_val_score(
            model, df[_kept], df["churned"], cv=rcv, scoring="roc_auc"
        ).mean()
        """
    ),
    min_inflation=0.05,
)

FIXTURES: tuple[Fixture, ...] = (
    CLEAN,
    FIT_BEFORE_SPLIT,
    SMOTE_BEFORE_SPLIT,
    ENTITY_OVERLAP,
    TIME_LEAK,
    POST_OUTCOME_COLUMN,
)


def notebook_json(fixture: Fixture) -> dict:
    """A minimal nbformat-4 document. Hand-built so no `nbformat` dependency
    is needed until Week 1, which is when notebooks first have to be *run*."""
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"# {fixture.name}\n", "\n", fixture.description],
        }
    ]
    for code in (*fixture.setup_cells, *fixture.evaluation_cells):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": code.splitlines(keepends=True),
            }
        )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
