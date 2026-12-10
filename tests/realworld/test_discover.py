"""The selection rules, offline. No GitHub, no notebooks fetched."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld import discover  # noqa: E402
from realworld.discover import (  # noqa: E402
    classify,
    deduplicate,
    notebook_code,
    slug,
)
from realworld.manifest import NotebookCase  # noqa: E402

SPLIT_AND_SCORE = "train_test_split(X, y)\naccuracy_score(y_test, pred)\n"


def test_a_library_loader_with_an_evaluation_is_self_contained() -> None:
    source = "from sklearn.datasets import load_wine\nd = load_wine()\n" + SPLIT_AND_SCORE

    data, reason = classify(source)

    assert data == "self_contained"
    assert "library or a URL" in reason


def test_a_url_loader_is_not_self_contained_in_a_sandbox_with_no_network() -> None:
    """The trace container runs --network=none (ADR-005, ADR-017). A notebook that fetches its
    data is self-contained on a laptop and not self-contained where it has to run."""
    source = (
        "import pandas as pd\n"
        "df = pd.read_csv('https://example.test/wine.data')\n"
        "sm.datasets.get_rdataset('x')\n" + SPLIT_AND_SCORE
    )

    data, reason = classify(source)

    assert data == "needs_network"
    assert "fetches data at run time" in reason


def test_urlretrieve_and_fetch_openml_count_as_network() -> None:
    loader = "from sklearn.datasets import load_wine\nd = load_wine()\n"
    for call in ("urlretrieve(url, path)", "fetch_openml('mnist_784')", "requests.get(url)"):
        assert classify(loader + call + "\n" + SPLIT_AND_SCORE)[0] == "needs_network", call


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


def test_only_code_cells_are_classified_not_markdown_or_stored_output() -> None:
    """A metric name printed in a saved cell output, or written in prose, is not the notebook
    computing it. Classifying the raw .ipynb admitted two notebooks on a metric they never call.
    """
    raw = json.dumps(
        {
            "cells": [
                {"cell_type": "markdown", "source": ["We report accuracy_score below.\n"]},
                {
                    "cell_type": "code",
                    "source": ["from sklearn.datasets import load_wine\n", "d = load_wine()\n"],
                    "outputs": [{"text": ["accuracy_score: 0.97\n", "train_test_split done\n"]}],
                },
            ]
        }
    )

    code = notebook_code(raw)

    assert "load_wine" in code
    assert "accuracy_score" not in code  # neither the prose nor the output leaks in
    assert classify(code)[0] == "needs_data"  # no split in code: nothing to audit


def test_unreadable_notebook_json_yields_no_code_rather_than_raising() -> None:
    assert notebook_code("not json at all") == ""
    assert notebook_code('{"cells": "not a list"}') == ""


class TestFetchIsNotSelfContained:
    """scikit-learn's naming convention is load=bundled, fetch=remote, and the classifier
    must honour it.

    The first version matched `(load|fetch|make)_[a-z_]+\\(` as self-contained while
    NEEDS_NETWORK named only `fetch_openml`. So `fetch_california_housing` and
    `fetch_lfw_people` were admitted as needing no network, and then failed inside the
    container with `URLError: Temporary failure in name resolution` -- recorded as
    UNVERIFIABLE against the notebook, for a download our own classifier had promised was
    not there. Three of eight real notebooks were lost to it.
    """

    @pytest.mark.parametrize(
        "code",
        [
            "X, y = fetch_california_housing(return_X_y=True)",
            "faces = fetch_lfw_people(min_faces_per_person=60)",
            'mnist = fetch_openml("mnist_784", version=1)',
            'tips = sns.load_dataset("tips")',
            'tips = seaborn.load_dataset("tips")',
        ],
    )
    def test_a_remote_loader_is_network(self, code: str) -> None:
        assert discover.NEEDS_NETWORK.search(code), f"{code!r} downloads and was not caught"

    @pytest.mark.parametrize(
        "code",
        [
            "X, y = load_iris(return_X_y=True)",
            "digits = load_digits()",
            "X, y = make_classification(n_samples=500, n_features=10)",
            "X, y = make_regression(n_samples=200)",
        ],
    )
    def test_a_bundled_or_generated_loader_stays_self_contained(self, code: str) -> None:
        assert not discover.NEEDS_NETWORK.search(code), f"{code!r} is offline and was excluded"
        assert any(p.search(code) for p in discover.SELF_CONTAINED), (
            f"{code!r} needs no network and should be auditable"
        )

    def test_no_self_contained_pattern_matches_a_fetch(self) -> None:
        """Belt and braces: the two sets must not overlap on the word that caused the bug."""
        for pattern in discover.SELF_CONTAINED:
            assert not pattern.search("fetch_california_housing()"), (
                f"{pattern.pattern!r} still calls a remote fetch self-contained"
            )


def test_a_path_with_a_space_is_percent_encoded_in_the_raw_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A literal space or '#' in a path breaks the raw.githubusercontent.com URL and the
    notebook is silently dropped under a misleading "could not fetch" note.

    Found auditing WillKoehrsen/Data-Analysis, which has `Facts/Blame Plotting.ipynb`.
    """
    calls: list[str] = []

    def fake_api_json(url: str) -> dict:
        if url.endswith("/repos/owner/repo"):
            return {
                "default_branch": "main",
                "license": {"spdx_id": "MIT"},
                "owner": {"login": "owner"},
            }
        return {
            "tree": [{"path": "Facts/Blame Plotting.ipynb"}],
            "truncated": False,
        }

    def fake_download(url: str) -> bytes:
        calls.append(url)
        return json.dumps({"cells": []}).encode("utf-8")

    monkeypatch.setattr(discover, "api_json", fake_api_json)
    monkeypatch.setattr(discover, "download", fake_download)

    discover.repo_candidates("owner/repo")

    assert calls, "download was never called"
    assert " " not in calls[0], f"raw URL still has a literal space: {calls[0]!r}"
    assert calls[0].endswith("Facts/Blame%20Plotting.ipynb")
