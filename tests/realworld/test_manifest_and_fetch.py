"""Provenance and pinning. No network: `download` is replaced everywhere."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld import fetch, manifest  # noqa: E402

BODY = b'{"cells": [], "metadata": {}, "nbformat": 4}'
SHA = hashlib.sha256(BODY).hexdigest()


def _case(**over: object) -> manifest.NotebookCase:
    base: dict[str, object] = {
        "id": "demo-nb",
        "page_url": "https://example.test/demo",
        "raw_url": "https://example.test/demo.ipynb",
        "author": "A Person",
        "licence": "MIT",
        "data": "self_contained",
    }
    return manifest.NotebookCase.model_validate(base | over)


@pytest.fixture(autouse=True)
def cases_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(manifest, "CASES", tmp_path / "cases")
    monkeypatch.setattr(fetch, "CASES", tmp_path / "cases")
    return tmp_path / "cases"


def test_each_notebook_gets_its_own_directory() -> None:
    """An interpreter resolves imports from the script's own folder, so two notebooks sharing
    one would let either import the other's helper module."""
    a, b = _case(id="one"), _case(id="two")

    assert a.path.parent != b.path.parent
    assert a.path.name == b.path.name == "notebook.ipynb"


def test_a_pinned_hash_that_no_longer_matches_is_not_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The whole point of pinning: an audited notebook cannot be swapped for another one."""
    monkeypatch.setattr(fetch, "download", lambda url: b"something else entirely")
    case = _case(sha256=SHA)

    status, got = fetch.fetch_one(case)

    assert status == "MISMATCH"
    assert got != SHA
    assert not case.path.exists()  # nothing landed on disk


def test_a_matching_hash_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch, "download", lambda url: BODY)
    case = _case(sha256=SHA)

    status, got = fetch.fetch_one(case)

    assert (status, got) == ("fetched", SHA)
    assert case.path.read_bytes() == BODY


def test_an_unpinned_notebook_is_fetched_but_flagged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fetch shows a hash; a human reads the notebook and pins it. One step, not none."""
    monkeypatch.setattr(fetch, "download", lambda url: BODY)

    status, got = fetch.fetch_one(_case())

    assert status == "fetched-unpinned"
    assert got == SHA


def test_an_unpinned_notebook_is_never_auditable() -> None:
    """Bytes nobody has looked at do not get executed, even in a container."""
    m = manifest.Manifest(cases=[_case(id="pinned", sha256=SHA), _case(id="loose")])

    assert [c.id for c in m.auditable()] == ["pinned"]
    assert [(c.id, why) for c, why in m.skipped()] == [
        ("loose", "not pinned: fetch it and record its hash")
    ]


def test_a_skipped_notebook_reports_the_reason_discovery_recorded() -> None:
    """Reported, not silently dropped -- and with the *true* reason.

    `data` is a coarse bucket: `classify()` puts everything it will not audit into
    `needs_data`, and the actual finding goes in `notes`. Returning the bucket's wording
    described 99 notebooks excluded for having no train/test split as "needs data that is
    not public", which is false and invites the wrong fix.
    """
    m = manifest.Manifest(
        cases=[
            _case(
                id="kaggle-one",
                sha256=SHA,
                data="needs_data",
                notes="notebooks/05.03.ipynb -- no train/test split or cross-validation",
            )
        ]
    )

    assert m.auditable() == []
    assert m.skipped()[0][1] == "no train/test split or cross-validation"


def test_the_recorded_reason_drops_the_file_path() -> None:
    """`notes` is "<path> -- <reason>"; a path is not an explanation."""
    case = _case(id="x-one", sha256=SHA, data="needs_data", notes="a/b/c.ipynb -- imports torch")

    assert case.skip_reason == "imports torch"


def test_a_note_with_no_reason_falls_back_rather_than_quoting_a_path() -> None:
    m = manifest.Manifest(
        cases=[_case(id="x-two", sha256=SHA, data="needs_network", notes="a/b/c.ipynb")]
    )

    reason = m.skipped()[0][1]
    assert "a/b/c.ipynb" not in reason
    assert "network" in reason


def test_a_non_http_url_is_refused() -> None:
    with pytest.raises(ValueError, match="non-http url"):
        fetch.download("file:///etc/passwd")


def test_an_oversized_response_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    class Response:
        def read(self, n: int) -> bytes:
            return b"x" * n  # always returns the cap + 1 the caller asked for

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(fetch, "MAX_BYTES", 16)
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **k: Response())

    with pytest.raises(ValueError, match="larger than"):
        fetch.download("https://example.test/huge.ipynb")


def test_the_manifest_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "notebooks.json"
    path.write_text(
        json.dumps({"cases": [json.loads(_case(sha256=SHA).model_dump_json())]}), encoding="utf-8"
    )

    assert [c.id for c in manifest.load(path).cases] == ["demo-nb"]


def test_a_missing_manifest_is_empty_not_an_error(tmp_path: Path) -> None:
    assert manifest.load(tmp_path / "nope.json").cases == []
