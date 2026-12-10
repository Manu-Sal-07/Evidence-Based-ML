"""LightGBM, XGBoost and CatBoost, end to end: trace, replay and intervention, all in containers.

The trace hooks listed both libraries since week 1 (`hooks._PATCHABLE_PREFIXES`) but the image
installed neither, so the path was never run. The Kaggle pilot (docs/benchmark/kaggle-pilot.md)
found them imported by 24 of 30 notebooks. These tests take two golden fixtures, swap only the
model, and hold them to the golden test's own bar: the planted bug is CONFIRMED and the corrected
score is within the fixtures' tolerance of the truth.

The truth is computed, never typed in, by running the fixture's bug-free twin in the same image
(the host environment does not install either library). Needs Docker and the image:
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
"""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from app.audit.analysis.runner import DockerAnalysisRunner
from app.audit.api import run_audit
from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures"
sys.path.insert(0, str(FIXTURES))
from audit_fixture_defs import (  # noqa: E402
    ENTITY_OVERLAP,
    SMOTE_BEFORE_SPLIT,
    TIME_LEAK,
    Fixture,
    notebook_json,
)

pytestmark = pytest.mark.integration

TOLERANCE: float = json.loads((FIXTURES / "truth.json").read_text(encoding="utf-8"))[
    "corrected_score_tolerance"
]
_RF_IMPORT = "from sklearn.ensemble import RandomForestClassifier"
_RF = "RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)"
_RCV = "RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)"

#: name -> (golden fixture, replacement import, replacement model, intervention that must confirm)
VARIANTS = {
    "smote_lightgbm": (
        SMOTE_BEFORE_SPLIT,
        "from lightgbm import LGBMClassifier",
        "LGBMClassifier(n_estimators=100, random_state=0, n_jobs=1, verbose=-1)",
        "MOVE_RESAMPLING_INTO_FOLDS",
    ),
    "entity_xgboost": (
        ENTITY_OVERLAP,
        "from xgboost import XGBClassifier",
        "XGBClassifier(n_estimators=100, random_state=0, n_jobs=1)",
        "GROUP_SPLIT",
    ),
    # Default `allow_writing_files`, as a Kaggle notebook leaves it: CatBoost then writes
    # `catboost_info/` into the working directory, which must be writable in the sandbox.
    "time_catboost": (
        TIME_LEAK,
        "from catboost import CatBoostClassifier",
        "CatBoostClassifier(iterations=200, random_seed=0, thread_count=1, verbose=0)",
        "TIME_SPLIT",
    ),
}


@pytest.fixture(scope="module", autouse=True)
def _image_available() -> None:
    probe = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", DEFAULT_IMAGE], capture_output=True, check=False
    )
    if probe.returncode != 0:
        pytest.skip("trace image not built")


def _swap(code: str, new_import: str, new_model: str) -> str:
    return code.replace(_RF_IMPORT, new_import).replace(_RF, new_model)


def _variant(name: str) -> tuple[Fixture, str]:
    fixture, new_import, new_model, intervention = VARIANTS[name]
    variant = dataclasses.replace(
        fixture,
        name=name,
        setup_cells=tuple(_swap(c, new_import, new_model) for c in fixture.setup_cells),
        evaluation_cells=tuple(_swap(c, new_import, new_model) for c in fixture.evaluation_cells),
        corrected_code=_swap(fixture.corrected_code, new_import, new_model),
    )
    # A swap that silently matched nothing would test Random Forest again and pass.
    assert _RF not in "".join((*variant.setup_cells, *variant.evaluation_cells))
    return variant, intervention


def _true_score(variant: Fixture, workdir: Path, *, rerun_evaluation: bool = False) -> float:
    """`rerun_evaluation` when the corrected code needs a value the evaluation computed, such as
    a tuned model's `study.best_params`: the bug-free twin is the user's own final model."""
    cells = (*variant.setup_cells, *(variant.evaluation_cells if rerun_evaluation else ()))
    script = workdir / "truth.py"
    script.write_text(
        "\n".join(cells) + "\n" + variant.corrected_code + "\nprint(TRUE_SCORE)\n",
        encoding="utf-8",
    )
    done = subprocess.run(  # noqa: S603, S607
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--tmpfs",
            "/tmp",  # noqa: S108 (container mount point, not a host temp file)
            "--user",
            "65534:65534",
            "--cap-drop=ALL",
            "--mount",
            f"type=bind,src={workdir.resolve()},dst=/truth,readonly",
            "--workdir",
            "/tmp",  # noqa: S108 (CatBoost writes catboost_info/ into the working directory)
            "--entrypoint",
            "python",
            DEFAULT_IMAGE,
            "/truth/truth.py",
        ],  # fmt: skip
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    return float(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("name", list(VARIANTS))
def test_a_boosted_model_bug_is_confirmed_and_corrected_to_the_truth(
    name: str, tmp_path: Path
) -> None:
    variant, intervention = _variant(name)
    notebook = tmp_path / f"{name}.ipynb"
    notebook.write_text(json.dumps(notebook_json(variant)), encoding="utf-8")

    result = run_audit(
        notebook, trace_runner=DockerTraceRunner(), analysis_runner=DockerAnalysisRunner()
    )
    truth = _true_score(variant, tmp_path)

    assert str(getattr(result.verdict, "value", result.verdict)) == "INFLATED"
    confirmed = [
        f for f in result.findings
        if f.intervention == intervention
        and str(getattr(f.status, "value", f.status)) == "CONFIRMED"
    ]  # fmt: skip
    assert confirmed, [(f.intervention, f.status) for f in result.findings]
    assert confirmed[0].ci_low is not None and confirmed[0].ci_low > 0
    assert result.corrected_score is not None
    assert abs(result.corrected_score - truth) <= TOLERANCE, (result.corrected_score, truth)


_LGBM = "LGBMClassifier(n_estimators=100, random_state=0, n_jobs=1, verbose=-1"


def _optuna_variant() -> Fixture:
    """SMOTE before the split, then an Optuna search on the leaked training set -- the usual
    Kaggle shape: many cross-validated trials, then one final fit on the best parameters.

    Every trial's `cross_val_score` is a top-level call the hooks record, so this checks the
    audit still finds the user's *final* model among them and confirms the planted bug.
    """
    base, _ = _variant("smote_lightgbm")
    tune = """
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        X_train, X_test, y_train, y_test = train_test_split(
            X_res, y_res, test_size=0.3, random_state=0, stratify=y_res
        )

        def objective(trial):
            params = {
                "num_leaves": trial.suggest_int("num_leaves", 8, 64),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            }
            model = LGBM_(**params)
            return cross_val_score(model, X_train, y_train, cv=3, scoring="roc_auc").mean()

        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)
        )
        study.optimize(objective, n_trials=5)
        """
    final = """
        clf = LGBM_(**study.best_params)
        clf.fit(X_train, y_train)
        score = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1])
        print(f"ROC AUC: {score:.4f}")
        """
    corrected = f"""
        model = ImbPipeline([
            ("smote", SMOTE(random_state=0)),
            ("lgbm", LGBM_(**study.best_params)),
        ])
        rcv = {_RCV}
        TRUE_SCORE = cross_val_score(
            model, df[features], df["fraud"], cv=rcv, scoring="roc_auc"
        ).mean()
        """

    def cell(text: str) -> str:
        return textwrap.dedent(text).strip("\n").replace("LGBM_(", _LGBM + ", ") + "\n"

    return dataclasses.replace(
        base,
        name="smote_lightgbm_optuna",
        evaluation_cells=(base.evaluation_cells[0], cell(tune), cell(final)),
        corrected_code=cell(corrected),
    )


def test_an_optuna_tuned_model_bug_is_confirmed_and_corrected_to_the_truth(
    tmp_path: Path,
) -> None:
    variant = _optuna_variant()
    notebook = tmp_path / "smote_lightgbm_optuna.ipynb"
    notebook.write_text(json.dumps(notebook_json(variant)), encoding="utf-8")

    result = run_audit(
        notebook, trace_runner=DockerTraceRunner(), analysis_runner=DockerAnalysisRunner()
    )
    truth = _true_score(variant, tmp_path, rerun_evaluation=True)

    assert str(getattr(result.verdict, "value", result.verdict)) == "INFLATED"
    confirmed = [
        f for f in result.findings
        if f.intervention == "MOVE_RESAMPLING_INTO_FOLDS"
        and str(getattr(f.status, "value", f.status)) == "CONFIRMED"
    ]  # fmt: skip
    assert confirmed, [(f.intervention, f.status, f.summary) for f in result.findings]
    assert result.corrected_score is not None
    assert abs(result.corrected_score - truth) <= TOLERANCE, (result.corrected_score, truth)
