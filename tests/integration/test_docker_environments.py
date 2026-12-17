"""The older trace image (ADR-027), end to end in containers: fallback, tracing and analysis.

A notebook written for the libraries of its day imports a name scikit-learn has since removed,
and oversamples every row before its split. In the current image it cannot run; the audit must
run it in the legacy image, trace the resampler there (the hooks once traced no sampler at all
in that image, and the same leak came back TRUSTWORTHY), analyse the capture in that same image,
and say in the report which image it used. Needs Docker and both images:
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
    docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:legacy \
      --build-arg PYTHON_VERSION=3.11 \
      --build-arg REQUIREMENTS=deploy/trace-requirements-legacy.txt .
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from app.audit.api import run_audit
from app.audit.environments import DEFAULT_IMAGES, LEGACY_IMAGE, DockerEnvironments, image_exists
from app.audit.judge.verdict import FindingStatus, Verdict

pytestmark = pytest.mark.integration

OVERSAMPLE_BEFORE_SPLIT = textwrap.dedent(
    """
    from imblearn.over_sampling import RandomOverSampler
    from sklearn.datasets import make_classification
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    {old_import}
    X, y = make_classification(n_samples=2000, n_features=8, n_informative=3, weights=[0.9],
                               flip_y=0.08, random_state=0)
    Xs, ys = RandomOverSampler(random_state=0).fit_resample(X, y)
    X_train, X_test, y_train, y_test = train_test_split(Xs, ys, test_size=0.3, random_state=0)
    model = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
    print("Accuracy:", round(accuracy_score(y_test, model.predict(X_test)), 4))
    """
)
#: Removed in scikit-learn 1.2; present in the legacy image's 1.1.3.
OLD_IMPORT = "from sklearn.metrics import plot_confusion_matrix"


@pytest.fixture(scope="module", autouse=True)
def _images_available() -> None:
    missing = [image for image in DEFAULT_IMAGES if not image_exists(image)]
    if missing:
        pytest.skip(f"trace image(s) not built: {missing}")


def _audit(code: str, tmp_path: Path):
    notebook = tmp_path / "nb.py"
    notebook.write_text(code, encoding="utf-8")
    environments = DockerEnvironments()
    result = run_audit(
        notebook, use_llm=False, trace_runner=environments, analysis_runner=environments
    )
    return result, environments.image


def _resampling(result):
    [finding] = [f for f in result.findings if f.intervention == "MOVE_RESAMPLING_INTO_FOLDS"]
    return finding


def test_an_old_notebook_runs_and_is_audited_in_the_legacy_image(tmp_path) -> None:
    result, image = _audit(OVERSAMPLE_BEFORE_SPLIT.format(old_import=OLD_IMPORT), tmp_path)

    assert image == LEGACY_IMAGE
    assert any("older trace image" in n and "plot_confusion_matrix" in n for n in result.notes)
    finding = _resampling(result)
    assert finding.status is FindingStatus.CONFIRMED, finding.detail
    assert result.verdict is Verdict.INFLATED
    assert result.corrected_score is not None and result.claimed_score is not None
    assert result.corrected_score < result.claimed_score - 0.05


def test_a_current_notebook_never_reaches_the_legacy_image(tmp_path) -> None:
    result, image = _audit(OVERSAMPLE_BEFORE_SPLIT.format(old_import=""), tmp_path)

    assert image == DEFAULT_IMAGES[0]
    assert not any("older trace image" in n for n in result.notes)
    assert _resampling(result).status is FindingStatus.CONFIRMED
    assert result.verdict is Verdict.INFLATED
