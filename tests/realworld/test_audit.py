"""`realworld/audit.py` -- the harness that runs strangers' notebooks.

Three properties matter here, and all three are about harness errors being told apart
from results. Week 5 lost a full Deepchecks sweep to a relative interpreter path that
recorded 33 "errors" indistinguishable from 33 real misses, so:

* a notebook that crashes is *recorded*, not raised -- one unrunnable notebook out of
  eight is data about real notebooks;
* a crash record carries the exception type and a traceback tail, so the next reader
  can tell ModuleNotFoundError (our image) from a bug in the notebook (their code);
* a case with no fetched file is reported as MISSING and produces no record at all --
  writing an error file for it would make a fetch failure look like an audit result.

No Docker and no network: `run_audit` and the runners are replaced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from realworld import audit
from realworld.manifest import NotebookCase


class FakeResult(BaseModel):
    verdict: str
    claimed_score: float | None = None


def _case(tmp_path: Path, *, id: str = "owner-nb", write: bool = True) -> NotebookCase:
    path = tmp_path / f"{id}" / "nb.ipynb"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"cells": [], "nbformat": 4, "nbformat_minor": 5}', encoding="utf-8")
    case = NotebookCase(
        id=id,
        page_url="https://github.com/owner/repo/blob/main/nb.ipynb",
        raw_url="https://raw.githubusercontent.com/owner/repo/main/nb.ipynb",
        author="owner",
        licence="mit",
        data="self_contained",
        sha256="0" * 64,
    )
    return case


@pytest.fixture(autouse=True)
def _no_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "_runners", lambda: {"trace_runner": None, "analysis_runner": None})


def _patch_run_audit(monkeypatch: pytest.MonkeyPatch, fn: Any) -> None:
    import app.audit.api as api

    monkeypatch.setattr(api, "run_audit", fn)


def test_a_successful_audit_is_dumped_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_run_audit(
        monkeypatch, lambda *a, **k: FakeResult(verdict="CONFIRMED", claimed_score=0.9)
    )
    case = _case(tmp_path)
    monkeypatch.setattr(type(case), "path", property(lambda self: tmp_path / self.id / "nb.ipynb"))

    record = audit.audit_one(case, repeats=3)

    assert record["result"] == {"verdict": "CONFIRMED", "claimed_score": 0.9}
    assert "error" not in record
    # Provenance travels with the measurement: a reviewer must be able to fetch the
    # exact bytes that produced it.
    assert record["sha256"] == "0" * 64
    assert record["page_url"].startswith("https://github.com/")
    assert record["licence"] == "mit"


def test_a_crash_is_recorded_with_its_type_and_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise ModuleNotFoundError("No module named 'tensorflow'")

    _patch_run_audit(monkeypatch, boom)
    case = _case(tmp_path)
    monkeypatch.setattr(type(case), "path", property(lambda self: tmp_path / self.id / "nb.ipynb"))

    record = audit.audit_one(case, repeats=1)

    assert record["error"].startswith("ModuleNotFoundError: No module named 'tensorflow'")
    assert "traceback_tail" in record
    # No result key at all: a missing measurement must not read as a measured null.
    assert "result" not in record
    assert isinstance(record["seconds"], float)


def test_the_error_string_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A notebook's exception message is untrusted text of unbounded length."""

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("x" * 50_000)

    _patch_run_audit(monkeypatch, boom)
    case = _case(tmp_path)
    monkeypatch.setattr(type(case), "path", property(lambda self: tmp_path / self.id / "nb.ipynb"))

    record = audit.audit_one(case, repeats=1)

    assert len(record["error"]) <= 500
    assert len(record["traceback_tail"]) <= 1500


def test_main_writes_one_file_per_case_and_skips_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results"
    monkeypatch.setattr(audit, "RESULTS", results)
    calls: list[str] = []

    def once(path: Path, **k: Any) -> Any:
        calls.append(str(path))
        return FakeResult(verdict="CLEAN")

    _patch_run_audit(monkeypatch, once)
    case = _case(tmp_path)
    monkeypatch.setattr(type(case), "path", property(lambda self: tmp_path / self.id / "nb.ipynb"))

    class M:
        def auditable(self) -> list[NotebookCase]:
            return [case]

        def skipped(self) -> list[tuple[NotebookCase, str]]:
            return []

    monkeypatch.setattr(audit, "load", lambda: M())
    monkeypatch.setattr("sys.argv", ["audit"])

    assert audit.main() == 0
    written = json.loads((results / "owner-nb.json").read_text(encoding="utf-8"))
    assert written["result"]["verdict"] == "CLEAN"

    # Second run must not re-audit: these runs cost minutes each, and a cached record is
    # the provenance the report reads.
    assert audit.main() == 0
    assert len(calls) == 1
    assert "cached" in capsys.readouterr().out


def test_a_missing_notebook_produces_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = tmp_path / "results"
    monkeypatch.setattr(audit, "RESULTS", results)
    _patch_run_audit(monkeypatch, lambda *a, **k: FakeResult(verdict="CLEAN"))
    case = _case(tmp_path, write=False)
    monkeypatch.setattr(type(case), "path", property(lambda self: tmp_path / self.id / "nb.ipynb"))

    class M:
        def auditable(self) -> list[NotebookCase]:
            return [case]

        def skipped(self) -> list[tuple[NotebookCase, str]]:
            return []

    monkeypatch.setattr(audit, "load", lambda: M())
    monkeypatch.setattr("sys.argv", ["audit"])

    assert audit.main() == 0
    assert "MISSING" in capsys.readouterr().out
    assert not (results / "owner-nb.json").exists()


def test_main_fails_loudly_when_nothing_is_auditable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exit 1, not 0: an empty sample is the one result that must not look like success."""
    monkeypatch.setattr(audit, "RESULTS", tmp_path / "results")

    class M:
        def auditable(self) -> list[NotebookCase]:
            return []

        def skipped(self) -> list[tuple[NotebookCase, str]]:
            return []

    monkeypatch.setattr(audit, "load", lambda: M())
    monkeypatch.setattr("sys.argv", ["audit"])

    assert audit.main() == 1
