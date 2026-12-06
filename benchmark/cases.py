"""Benchmark cases: realistic notebooks with a bug planted by construction (Week 5).

Each case is a notebook built on a real public dataset that ships inside scikit-learn (breast
cancer, wine, digits), so the suite needs no download and is hermetic. A bug is planted by
changing the *evaluation protocol* only, never the data, and its ground truth comes from running
the same notebook with the protocol corrected (`TRUE_SCORE`), never from typing a number in.

Two honest limits, stated here because a benchmark that hides them is marketing:

* These are **semi-synthetic**. They test whether the tool finds bugs of the kinds it was built
  for, in a setting where the answer is known. They say nothing about messy real notebooks;
  the real-notebook set (`benchmark/real/`, Week 6) is reported separately for that reason.
* Label noise is injected on some cases so the real signal is weak enough for a leak to matter.
  A clean breast-cancer model scores AUC 0.99, and no preprocessing leak can inflate that.

The families: fit-before-split, resample-before-split, entity overlap, time order, a post-outcome
column, duplicates across the split, two combinations, and clean controls.
"""

from __future__ import annotations

import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

_FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "audit_fixtures"
if str(_FIXTURES) not in sys.path:
    sys.path.insert(0, str(_FIXTURES))

from audit_fixture_defs import Fixture  # noqa: E402


def _src(text: str, **fill: object) -> str:
    out = textwrap.dedent(text).strip("\n") + "\n"
    for key, value in fill.items():
        out = out.replace(f"<<{key}>>", str(value))
    return out


@dataclass(frozen=True)
class Case:
    fixture: Fixture
    family: str
    #: The interventions that should be CONFIRMED. Empty for a clean notebook.
    expected: tuple[str, ...]
    #: A planted bug that changes the score by less than this is not a usable positive.
    min_inflation: float = 0.0

    @property
    def name(self) -> str:
        return self.fixture.name


_RCV = "RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)"

_IMPORTS = """
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
"""

#: One snippet per dataset: leaves a frame `df` with the target in `label`.
_DATA = {
    "bc": """
        _raw = load_breast_cancer(as_frame=True).frame
        df = _raw.rename(columns=lambda c: c.replace(" ", "_")).rename(columns={"target": "label"})
        """,
    "wine": """
        df = load_wine(as_frame=True).frame.rename(columns={"target": "label"})
        df["label"] = (df["label"] == 0).astype(int)
        """,
    "digits": """
        df = load_digits(as_frame=True).frame.rename(columns={"target": "label"})
        df["label"] = (df["label"] == 3).astype(int)
        """,
}


def _noisy(seed: int, flip: float) -> str:
    """Flip a fraction of the labels so the genuine signal is imperfect."""
    if flip <= 0:
        return ""
    return _src(
        """
        _rng = np.random.default_rng(<<SEED>>)
        _flip = _rng.random(len(df)) < <<FLIP>>
        df.loc[_flip, "label"] = 1 - df.loc[_flip, "label"]
        """,
        SEED=seed,
        FLIP=flip,
    )


def _load(data: str, seed: int, flip: float = 0.0, rows: int | None = None) -> tuple[str, ...]:
    """Cells that leave `df` and `features`."""
    sample = (
        f"df = df.sample(n={rows}, random_state={seed}).reset_index(drop=True)\n" if rows else ""
    )
    return (
        _src(_IMPORTS),
        _src(_DATA[data])
        + sample
        + _noisy(seed, flip)
        + 'features = [c for c in df.columns if c != "label"]\n',
    )


def _case(
    *,
    name: str,
    family: str,
    expected: tuple[str, ...],
    description: str,
    setup: tuple[str, ...],
    evaluation: tuple[str, ...],
    corrected: str,
    min_inflation: float = 0.05,
) -> Case:
    clean = not expected
    return Case(
        fixture=Fixture(
            name=name,
            bug=None if clean else family,
            expected_intervention=expected[0] if expected else None,
            description=description,
            setup_cells=setup,
            evaluation_cells=evaluation,
            corrected_code=corrected,
            min_inflation=0.0,
        ),
        family=family,
        expected=expected,
        min_inflation=0.0 if clean else min_inflation,
    )


# --- fit before split ---------------------------------------------------------------------------
def fit_before_split(
    name: str, data: str, seed: int, noise: int, rows: int, k: int, flip: float
) -> Case:
    setup = _load(data, seed, flip, rows)
    setup += (
        _src(
            """
            _rng = np.random.default_rng(<<SEED>>)
            _aux = pd.DataFrame(
                _rng.normal(size=(len(df), <<NOISE>>)), columns=[f"aux_{i}" for i in range(<<NOISE>>)]
            )
            df = pd.concat([df, _aux], axis=1)
            features = [c for c in df.columns if c != "label"]
            """,
            SEED=seed,
            NOISE=noise,
        ),
    )
    evaluation = (
        _src(
            """
            X_scaled = StandardScaler().fit_transform(df[features])
            X_selected = SelectKBest(f_classif, k=<<K>>).fit_transform(X_scaled, df["label"])
            """,
            K=k,
        ),
        _src(
            """
            X_train, X_test, y_train, y_test = train_test_split(
                X_selected, df["label"], test_size=0.3, random_state=0, stratify=df["label"]
            )
            clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
            score = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    corrected = _src(
        f"""
        model = make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=<<K>>), LogisticRegression(max_iter=1000)
        )
        TRUE_SCORE = cross_val_score(
            model, df[features], df["label"], cv={_RCV}, scoring="roc_auc"
        ).mean()
        """,
        K=k,
    )
    return _case(
        name=name,
        family="FIT_BEFORE_SPLIT",
        expected=("MOVE_TRANSFORMERS_INTO_FOLDS",),
        description=f"{data}: {noise} noise columns added, scaler and top-{k} selection fitted on all rows.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- resampling before split --------------------------------------------------------------------
def smote_before_split(name: str, data: str, seed: int, keep_positive: float, flip: float) -> Case:
    setup = _load(data, seed, flip)
    setup += (
        _src(
            """
            _neg = df[df["label"] == 0]
            _pos = df[df["label"] == 1].sample(frac=<<KEEP>>, random_state=<<SEED>>)
            df = pd.concat([_neg, _pos]).sample(frac=1.0, random_state=<<SEED>>).reset_index(drop=True)
            """,
            KEEP=keep_positive,
            SEED=seed,
        ),
    )
    evaluation = (
        _src('X_res, y_res = SMOTE(random_state=0).fit_resample(df[features], df["label"])'),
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
    )
    corrected = _src(
        f"""
        model = ImbPipeline([
            ("smote", SMOTE(random_state=0)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)),
        ])
        TRUE_SCORE = cross_val_score(
            model, df[features], df["label"], cv={_RCV}, scoring="roc_auc"
        ).mean()
        """
    )
    return _case(
        name=name,
        family="RESAMPLE_BEFORE_SPLIT",
        expected=("MOVE_RESAMPLING_INTO_FOLDS",),
        description=f"{data}: positives kept at {keep_positive:.0%}, SMOTE applied before the split.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- entity overlap -----------------------------------------------------------------------------
def entity_overlap(
    name: str, data: str, seed: int, entities: int, copies: int, flip: float
) -> Case:
    """Each entity keeps its static attributes (exact repeats) and gets one per-visit measurement."""
    setup = _load(data, seed, 0.0)
    setup += (
        _src(
            """
            _base = df.sample(n=<<ENTITIES>>, random_state=<<SEED>>).reset_index(drop=True)
            _rng = np.random.default_rng(<<SEED>>)
            _flip = _rng.random(len(_base)) < <<FLIP>>
            _base.loc[_flip, "label"] = 1 - _base.loc[_flip, "label"]
            _base["entity_id"] = np.arange(len(_base))
            df = _base.loc[_base.index.repeat(<<COPIES>>)].reset_index(drop=True)
            df["visit_measure"] = _rng.normal(size=len(df))
            features = [c for c in df.columns if c not in ("label", "entity_id")]
            """,
            ENTITIES=entities,
            COPIES=copies,
            SEED=seed,
            FLIP=flip,
        ),
    )
    evaluation = (
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = KFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(clf, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    corrected = _src(
        """
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        _scores = []
        for _seed in range(5):
            _cv = GroupKFold(n_splits=5, shuffle=True, random_state=_seed)
            _scores.extend(
                cross_val_score(
                    clf, df[features], df["label"], cv=_cv,
                    groups=df["entity_id"], scoring="roc_auc",
                )
            )
        TRUE_SCORE = float(np.mean(_scores))
        """
    )
    return _case(
        name=name,
        family="ENTITY_OVERLAP",
        expected=("GROUP_SPLIT",),
        description=f"{data}: {entities} entities, {copies} visits each, random row-level folds.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- time order ---------------------------------------------------------------------------------
def time_leak(name: str, seed: int, days: int, lo: int, hi: int, p_hi: float) -> Case:
    setup = (
        _src(_IMPORTS),
        _src(
            """
            rng = np.random.default_rng(<<SEED>>)
            n_days = <<DAYS>>
            dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
            regime = np.zeros(n_days, dtype=int)
            day, state = 0, 0
            while day < n_days:
                length = int(rng.integers(<<LO>>, <<HI>>))
                regime[day : day + length] = state
                state = 1 - state
                day += length
            p_event = np.where(regime == 1, <<PHI>>, 1 - <<PHI>>)
            df = pd.DataFrame({"event_date": dates})
            df["day_number"] = np.arange(n_days)
            for i in range(3):
                df[f"signal{i}"] = rng.normal(size=n_days) + 0.2 * regime * (i == 0)
            df["label"] = (rng.random(n_days) < p_event).astype(int)
            features = ["day_number", "signal0", "signal1", "signal2"]
            """,
            SEED=seed,
            DAYS=days,
            LO=lo,
            HI=hi,
            PHI=p_hi,
        ),
    )
    evaluation = (
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(clf, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    corrected = _src(
        """
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        _ordered = df.sort_values("event_date")
        TRUE_SCORE = float(
            cross_val_score(
                clf, _ordered[features], _ordered["label"],
                cv=TimeSeriesSplit(n_splits=5), scoring="roc_auc",
            ).mean()
        )
        """
    )
    return _case(
        name=name,
        family="TIME_ORDER_VIOLATED",
        expected=("TIME_SPLIT",),
        description=f"{days} daily rows, regimes of {lo}-{hi} days, shuffled folds.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- a column recorded after the outcome --------------------------------------------------------
def post_outcome(name: str, data: str, seed: int, shape: float, flip: float) -> Case:
    """`shape` is the gamma shape for positives; a lower value makes the leak subtler."""
    setup = _load(data, seed, flip)
    setup += (
        _src(
            """
            _rng = np.random.default_rng(<<SEED>>)
            df["followup_minutes"] = np.where(
                df["label"] == 1,
                _rng.gamma(<<SHAPE>>, 2.0, size=len(df)),
                _rng.gamma(0.7, 2.0, size=len(df)),
            )
            features = [c for c in df.columns if c != "label"]
            """,
            SEED=seed,
            SHAPE=shape,
        ),
    )
    evaluation = (
        _src(
            """
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(model, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    corrected = _src(
        f"""
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        _kept = [c for c in features if c != "followup_minutes"]
        TRUE_SCORE = cross_val_score(
            model, df[_kept], df["label"], cv={_RCV}, scoring="roc_auc"
        ).mean()
        """
    )
    return _case(
        name=name,
        family="POST_OUTCOME_COLUMN",
        expected=("DROP_COLUMN",),
        description=f"{data}: `followup_minutes` is recorded after the outcome (gamma shape {shape}).",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- duplicates across the split ----------------------------------------------------------------
def duplicates(name: str, data: str, seed: int, dup_fraction: float, flip: float) -> Case:
    setup = _load(data, seed, flip)
    setup += (
        _src(
            """
            _extra = df.sample(frac=<<FRAC>>, random_state=<<SEED>>)
            df = pd.concat([df, _extra]).sample(frac=1.0, random_state=<<SEED>>).reset_index(drop=True)
            """,
            FRAC=dup_fraction,
            SEED=seed,
        ),
    )
    evaluation = (
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = KFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(clf, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    corrected = _src(
        f"""
        _uniq = df.drop_duplicates().reset_index(drop=True)
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        TRUE_SCORE = cross_val_score(
            clf, _uniq[features], _uniq["label"], cv={_RCV}, scoring="roc_auc"
        ).mean()
        """
    )
    return _case(
        name=name,
        family="DUPLICATES_ACROSS_SPLIT",
        expected=("DEDUPLICATE_THEN_SPLIT",),
        description=f"{data}: {dup_fraction:.0%} of rows appear twice, then random folds.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- two bugs at once ---------------------------------------------------------------------------
def combo_post_outcome_and_duplicates(name: str, data: str, seed: int, flip: float) -> Case:
    setup = _load(data, seed, flip)
    setup += (
        _src(
            """
            _rng = np.random.default_rng(<<SEED>>)
            df["followup_minutes"] = np.where(
                df["label"] == 1, _rng.gamma(3.0, 2.0, size=len(df)), _rng.gamma(0.7, 2.0, size=len(df))
            )
            _extra = df.sample(frac=0.4, random_state=<<SEED>>)
            df = pd.concat([df, _extra]).sample(frac=1.0, random_state=<<SEED>>).reset_index(drop=True)
            features = [c for c in df.columns if c != "label"]
            """,
            SEED=seed,
        ),
    )
    evaluation = (
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = KFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(clf, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    corrected = _src(
        f"""
        _uniq = df.drop_duplicates().reset_index(drop=True)
        _kept = [c for c in features if c != "followup_minutes"]
        clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        TRUE_SCORE = cross_val_score(
            clf, _uniq[_kept], _uniq["label"], cv={_RCV}, scoring="roc_auc"
        ).mean()
        """
    )
    return _case(
        name=name,
        family="POST_OUTCOME_AND_DUPLICATES",
        expected=("DROP_COLUMN", "DEDUPLICATE_THEN_SPLIT"),
        description=f"{data}: a post-outcome column and 40% duplicated rows together.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


# --- clean controls -----------------------------------------------------------------------------
def clean_pipeline(
    name: str, data: str, seed: int, flip: float, model: str, rows: int | None = None
) -> Case:
    setup = _load(data, seed, flip, rows)
    estimator = {
        "lr": "make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))",
        "rf": "RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)",
    }[model]
    evaluation = (
        _src(
            """
            model = <<MODEL>>
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(model, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """,
            MODEL=estimator,
        ),
    )
    corrected = _src(
        f"""
        model = <<MODEL>>
        TRUE_SCORE = cross_val_score(
            model, df[features], df["label"], cv={_RCV}, scoring="roc_auc"
        ).mean()
        """,
        MODEL=estimator,
    )
    return _case(
        name=name,
        family="CLEAN",
        expected=(),
        description=f"{data}: {model} evaluated by cross-validation, preprocessing inside the pipeline.",
        setup=setup,
        evaluation=evaluation,
        corrected=corrected,
    )


def clean_selection_in_pipeline(
    name: str, data: str, seed: int, noise: int, rows: int, flip: float
) -> Case:
    """The correct twin of `fit_before_split`: the same noisy wide data, selection inside the pipeline."""
    buggy = fit_before_split(name, data, seed, noise, rows, 20, flip)
    evaluation = (
        _src(
            """
            model = make_pipeline(
                StandardScaler(), SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)
            )
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(model, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    return _case(
        name=name,
        family="CLEAN",
        expected=(),
        description=f"{data}: {noise} noise columns, but selection is inside the cross-validated pipeline.",
        setup=buggy.fixture.setup_cells,
        evaluation=evaluation,
        corrected=buggy.fixture.corrected_code,
    )


def clean_grouped(name: str, data: str, seed: int, entities: int, copies: int, flip: float) -> Case:
    """Repeated entities, split correctly by entity: nothing to find."""
    buggy = entity_overlap(name, data, seed, entities, copies, flip)
    evaluation = (
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            cv = GroupKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(
                clf, df[features], df["label"], cv=cv, groups=df["entity_id"], scoring="roc_auc"
            )
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    return _case(
        name=name,
        family="CLEAN",
        expected=(),
        description=f"{data}: repeated entities, split by entity with GroupKFold.",
        setup=buggy.fixture.setup_cells,
        evaluation=evaluation,
        corrected=buggy.fixture.corrected_code,
    )


def clean_time(name: str, seed: int, days: int, lo: int, hi: int, p_hi: float) -> Case:
    buggy = time_leak(name, seed, days, lo, hi, p_hi)
    evaluation = (
        _src(
            """
            clf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
            _ordered = df.sort_values("event_date")
            scores = cross_val_score(
                clf, _ordered[features], _ordered["label"],
                cv=TimeSeriesSplit(n_splits=5), scoring="roc_auc",
            )
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    return _case(
        name=name,
        family="CLEAN",
        expected=(),
        description="Daily rows validated with TimeSeriesSplit: every fold trains on the past only.",
        setup=buggy.fixture.setup_cells,
        evaluation=evaluation,
        corrected=buggy.fixture.corrected_code,
    )


def clean_smote_in_pipeline(
    name: str, data: str, seed: int, keep_positive: float, flip: float
) -> Case:
    buggy = smote_before_split(name, data, seed, keep_positive, flip)
    evaluation = (
        _src(
            """
            model = ImbPipeline([
                ("smote", SMOTE(random_state=0)),
                ("rf", RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)),
            ])
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
            scores = cross_val_score(model, df[features], df["label"], cv=cv, scoring="roc_auc")
            score = scores.mean()
            print(f"ROC AUC: {score:.4f}")
            """
        ),
    )
    return _case(
        name=name,
        family="CLEAN",
        expected=(),
        description=f"{data}: imbalanced, SMOTE inside an imblearn pipeline so only training folds are resampled.",
        setup=buggy.fixture.setup_cells,
        evaluation=evaluation,
        corrected=buggy.fixture.corrected_code,
    )


def build_cases() -> tuple[Case, ...]:
    return (
        # fit before split
        fit_before_split("fit_bc_a", "bc", 11, 500, 220, 25, 0.33),
        fit_before_split("fit_bc_b", "bc", 12, 600, 200, 15, 0.35),
        fit_before_split("fit_wine_a", "wine", 13, 400, 178, 20, 0.30),
        fit_before_split("fit_digits_a", "digits", 14, 500, 300, 20, 0.30),
        # resampling before split
        smote_before_split("smote_bc_a", "bc", 21, 0.15, 0.20),
        smote_before_split("smote_digits_a", "digits", 22, 0.50, 0.15),
        smote_before_split("smote_wine_a", "wine", 23, 0.40, 0.15),
        smote_before_split("smote_bc_b", "bc", 24, 0.10, 0.25),
        # entity overlap
        entity_overlap("entity_bc_a", "bc", 31, 120, 8, 0.30),
        entity_overlap("entity_wine_a", "wine", 32, 100, 10, 0.30),
        entity_overlap("entity_digits_a", "digits", 33, 150, 8, 0.30),
        entity_overlap("entity_bc_b", "bc", 34, 200, 6, 0.35),
        # time order
        time_leak("time_a", 41, 900, 45, 90, 0.90),
        time_leak("time_b", 42, 700, 30, 70, 0.85),
        time_leak("time_c", 43, 1200, 60, 120, 0.90),
        time_leak("time_d", 44, 800, 40, 80, 0.80),
        # post-outcome column
        post_outcome("post_bc_a", "bc", 51, 4.0, 0.20),
        post_outcome("post_wine_a", "wine", 52, 4.0, 0.15),
        post_outcome("post_digits_a", "digits", 53, 4.0, 0.15),
        post_outcome("post_bc_subtle", "bc", 54, 1.6, 0.25),
        # duplicates across the split
        duplicates("dup_bc_a", "bc", 61, 0.5, 0.30),
        duplicates("dup_wine_a", "wine", 62, 0.6, 0.30),
        duplicates("dup_digits_a", "digits", 63, 0.5, 0.20),
        # two bugs at once
        combo_post_outcome_and_duplicates("combo_bc_a", "bc", 71, 0.25),
        combo_post_outcome_and_duplicates("combo_wine_a", "wine", 72, 0.20),
        # clean controls
        clean_pipeline("clean_bc_lr", "bc", 81, 0.10, "lr"),
        clean_pipeline("clean_wine_rf", "wine", 82, 0.10, "rf"),
        clean_pipeline("clean_digits_lr", "digits", 83, 0.10, "lr"),
        clean_selection_in_pipeline("clean_selection_bc", "bc", 84, 400, 250, 0.30),
        clean_grouped("clean_grouped_wine", "wine", 85, 100, 10, 0.30),
        clean_time("clean_time_a", 86, 900, 45, 90, 0.90),
        clean_smote_in_pipeline("clean_smote_bc", "bc", 87, 0.15, 0.20),
        clean_pipeline("clean_bc_rf_small", "bc", 88, 0.20, "rf", rows=300),
    )
