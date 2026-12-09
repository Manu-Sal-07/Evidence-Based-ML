"""The selection rules, offline. No GitHub, no notebooks fetched."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld.discover import classify, deduplicate, slug  # noqa: E402
from realworld.manifest import NotebookCase  # noqa: E402

SPLIT_AND_SCORE = "train_test_split(X, y)\naccuracy_score(y_test, pred)\n"


def test_a_library_loader_with_an_evaluation_is_self_contained() -> None:
    source = "from sklearn.datasets import load_wine\nd = load_wine()\n" + SPLIT_AND_SCORE

    data, reason = classify(source)

    assert data == "self_contained"
    assert "library or a URL" in reason


def test_a_url_loader_counts_as_self_contained() -> None:
    source = (
        "import pandas as pd\n"
        "df = pd.read_csv('https://example.test/wine.data')\n"
        "sm.datasets.get_rdataset('x')\n" + SPLIT_AND_SCORE
    )

    assert classify(source)[0] == "self_contained"


def test_a_local_csv_needs_data() -> None:
    """The commonest reason a public notebook cannot be audited anywhere but its author's box."""
    source = "df = pd.read_csv('wine.data')\n" + SPLIT_AND_SCORE

    data, reason = classify(source)

    assert data == "needs_data"
    assert "local file" in reason


def test_a_notebook_with_no_split_has_no_protocol_to_correct() -> None:
    """A plotting or text-processing chapter has no claimed score to inflate."""
    source = "from sklearn.datasets import load_iris\nd = load_iris()\nplt.plot(d.data)\n"

    data, reason = classify(source)

    assert data == "needs_data"
    assert "no train/test split" in reason


def test_a_clustering_metric_is_not_a_claimed_score() -> None:
    """`silhouette_score` matched a bare `_score(` and let K-Means through the first pass. There
    is no held-out accuracy for a corrected protocol to move."""
    source = (
        "from sklearn.datasets import load_digits\nd = load_digits()\n"
        "from sklearn.model_selection import train_test_split\n"
        "train_test_split(d.data)\nsilhouette_score(X, labels)\n"
    )

    data, reason = classify(source)

    assert data == "needs_data"
    assert "no supervised metric" in reason


def test_a_split_without_any_metric_is_rejected() -> None:
    source = (
        "from sklearn.datasets import load_wine\nd = load_wine()\n"
        "X_tr, X_te = train_test_split(d.data)\nmodel.fit(X_tr)\n"
    )

    assert classify(source)[0] == "needs_data"


def test_both_a_split_and_a_supervised_metric_are_required_not_either() -> None:
    """The original filter used `any`, so one of the two sufficed."""
    loader = "from sklearn.datasets import load_wine\nd = load_wine()\n"

    assert classify(loader + "train_test_split(X, y)\n")[0] == "needs_data"
    assert classify(loader + "accuracy_score(y, p)\n")[0] == "needs_data"
    assert classify(loader + "train_test_split(X, y)\naccuracy_score(y, p)\n")[0] == (
        "self_contained"
    )


def test_a_local_read_is_forgiven_when_the_notebook_also_loads_from_a_library() -> None:
    """Many notebooks read a local helper file and still get their X, y from sklearn; the test is
    whether it can run here, not whether every read is remote."""
    source = (
        "from sklearn.datasets import load_breast_cancer\n"
        "d = load_breast_cancer()\n"
        "notes = pd.read_csv('notes.csv')\n" + SPLIT_AND_SCORE
    )

    assert classify(source)[0] == "self_contained"


def test_the_classifier_never_runs_the_notebook() -> None:
    """Hostile text is classified, not evaluated: discovery happens in the parent process."""
    source = "import os\nos.system('rm -rf /')\n" + SPLIT_AND_SCORE

    assert classify(source)[0] == "needs_data"  # no data source, so not auditable


def test_notebooks_differing_only_at_the_end_get_different_ids() -> None:
    """ch13_part1/2/3 share a long prefix. Truncating the tail collided all three."""
    repo = "python-machine-learning-book-3rd-edition"
    ids = {slug("rasbt", repo, f"ch13/ch13_part{n}.ipynb") for n in (1, 2, 3)}

    assert len(ids) == 3


def test_every_generated_id_satisfies_the_manifest_pattern() -> None:
    pattern = NotebookCase.model_fields["id"].metadata[0].pattern
    for path in ("ch03/ch03.ipynb", "a/b/Some_Long_Notebook Name!.ipynb", "x.ipynb"):
        assert re.fullmatch(pattern, slug("owner", "Repo-Name_Here", path)), path


def test_a_residual_collision_is_made_unique() -> None:
    cases = [{"id": "same", "data": "x"}, {"id": "same", "data": "x"}, {"id": "other", "data": "x"}]

    out = deduplicate(cases)

    assert len({c["id"] for c in out}) == 3
    assert out[0]["id"] == "same"  # the first keeps the plain id


def test_deduplicated_ids_still_satisfy_the_pattern() -> None:
    pattern = NotebookCase.model_fields["id"].metadata[0].pattern
    cases = [{"id": "a" * 48, "data": "x"} for _ in range(3)]

    for case in deduplicate(cases):
        assert re.fullmatch(pattern, case["id"]), case["id"]


def test_a_deep_learning_notebook_is_skipped_not_run() -> None:
    """The trace image installs pandas/numpy/sklearn/pydantic only. Running this and recording
    the ImportError would blame the notebook for our container's contents."""
    source = (
        "import tensorflow as tf\nfrom sklearn.datasets import load_digits\n"
        "d = load_digits()\ntrain_test_split(d.data, d.target)\naccuracy_score(y, p)\n"
    )

    data, reason = classify(source)

    assert data == "needs_library"
    assert "tensorflow" in reason


def test_torch_counts_too() -> None:
    source = (
        "from torch import nn\nfrom sklearn.datasets import load_wine\nd = load_wine()\n"
        "train_test_split(d.data, d.target)\naccuracy_score(y, p)\n"
    )

    assert classify(source)[0] == "needs_library"
