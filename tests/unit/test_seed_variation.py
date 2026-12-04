"""Seed variation (week 1): the one mode where hooks change behaviour, so the
tests are about exactly where it does and does not."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from app.audit.trace.model import ClaimedScore, PipelineTrace
from app.audit.trace.runner import LocalTraceRunner
from app.audit.trace.stability import run_with_seed_variation

FIXTURES = Path(__file__).resolve().parents[1] / "audit_fixtures"

SPLIT_SCRIPT = textwrap.dedent(
    """
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    X, y = make_classification(n_samples=300, n_features=20, flip_y=0.2, random_state=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    clf = RandomForestClassifier(n_estimators=20, random_state=0)
    clf.fit(Xtr, ytr)
    print("AUC", round(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]), 6))
    print("rs_after", clf.random_state)
    """
)

CV_SCRIPT = textwrap.dedent(
    """
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import KFold, cross_val_score
    X, y = make_classification(n_samples=200, n_features=10, flip_y=0.3, random_state=0)
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    print("CV", round(cross_val_score(LogisticRegression(), X, y, cv=cv).mean(), 6))
    print("cv_rs_after", cv.random_state)
    """
)


def _run(script: Path, tmp: Path, offset: int | None) -> str:
    if offset is None:
        cmd = [sys.executable, str(script)]
    else:
        cmd = [
            sys.executable, "-m", "app.audit.trace.script_runner",
            "--out", str(tmp / f"t{offset}.jsonl"), "--seed-offset", str(offset), str(script),
        ]  # fmt: skip
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=True).stdout


def _line(out: str, key: str) -> str:
    return next(line for line in out.splitlines() if line.startswith(key))


@pytest.fixture
def split_script(tmp_path: Path) -> Path:
    path = tmp_path / "split.py"
    path.write_text(SPLIT_SCRIPT, encoding="utf-8")
    return path


def test_offset_zero_is_identical_to_a_plain_run(split_script: Path, tmp_path: Path) -> None:
    plain = _line(_run(split_script, tmp_path, None), "AUC")
    assert _line(_run(split_script, tmp_path, 0), "AUC") == plain


def test_a_nonzero_offset_changes_split_and_model_seeds(split_script: Path, tmp_path: Path) -> None:
    base = _line(_run(split_script, tmp_path, 0), "AUC")
    assert _line(_run(split_script, tmp_path, 1), "AUC") != base


def test_the_users_own_objects_get_their_seeds_back(split_script: Path, tmp_path: Path) -> None:
    """The shift is for the duration of a call. Leaving `random_state=1` on the
    user's estimator would make a later `print(clf.random_state)` lie."""
    assert _line(_run(split_script, tmp_path, 1), "rs_after") == "rs_after 0"


def test_a_generator_splitter_is_shifted_and_restored(tmp_path: Path) -> None:
    """`KFold.split` is a generator: its body runs lazily, after the wrapper
    has returned. A shift around the call alone would do nothing."""
    script = tmp_path / "cv.py"
    script.write_text(CV_SCRIPT, encoding="utf-8")

    base = _run(script, tmp_path, 0)
    shifted = _run(script, tmp_path, 1)

    assert _line(shifted, "CV") != _line(base, "CV")
    assert _line(shifted, "cv_rs_after") == "cv_rs_after 0"


def test_stability_summary_reports_spread_from_a_baseline_and_two_reruns() -> None:
    class Fake:
        def __init__(self) -> None:
            self.scores = {1: 0.70, 2: 0.80}

        def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace:
            return PipelineTrace(
                runner="local-script",
                ok=True,
                duration_seconds=0,
                events=[],
                claimed_score=ClaimedScore(
                    value=self.scores[seed_offset], metric="m", source="printed"
                ),
            )

    baseline = PipelineTrace(
        runner="local-script", ok=True, duration_seconds=0, events=[],
        claimed_score=ClaimedScore(value=0.75, metric="m", source="printed"),
    )  # fmt: skip

    summary = run_with_seed_variation(Fake(), Path("x.py"), baseline)

    assert summary is not None
    assert summary.offsets == [0, 1, 2] and summary.scores == [0.75, 0.70, 0.80]
    assert summary.spread == pytest.approx(0.10) and summary.std == pytest.approx(0.05)


def test_no_claimed_score_means_no_stability_claim() -> None:
    baseline = PipelineTrace(runner="local-script", ok=True, duration_seconds=0, events=[])
    assert run_with_seed_variation(LocalTraceRunner(), Path("x.py"), baseline) is None


def _fixture_script(name: str, dest: Path) -> Path:
    nb = json.loads((FIXTURES / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    dest.write_text(
        "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"),
        encoding="utf-8",
    )
    return dest


def test_a_single_holdout_score_is_visibly_less_stable_than_a_repeated_one(tmp_path: Path) -> None:
    """On the fixtures: `fit_before_split` claims one 90-row holdout score, and
    its score moves with the seed; `clean` claims a 5-fold mean over 1000 rows
    of an easy problem, and barely moves."""
    runner = LocalTraceRunner(total_timeout=600)
    spreads: dict[str, float] = {}
    for name in ("fit_before_split", "clean"):
        script = _fixture_script(name, tmp_path / f"{name}.py")
        baseline = runner.run(script)
        summary = run_with_seed_variation(runner, script, baseline)
        assert summary is not None and len(summary.scores) == 3, summary
        spreads[name] = summary.spread

    assert spreads["fit_before_split"] > spreads["clean"]
    assert spreads["clean"] < 0.02
