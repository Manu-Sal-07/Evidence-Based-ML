"""The ADR-030 collector's selection rules, offline: a fake `gh` stands in for GitHub."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from realworld import agent_scan  # noqa: E402
from realworld.agent_scan import GROUPS, marker_in  # noqa: E402


def test_markers_are_found_case_insensitively() -> None:
    assert marker_in("fix\n\nco-authored-by: claude <noreply@anthropic.com>") == (
        "Co-Authored-By: Claude"
    )
    assert marker_in("Add model\n\nCo-authored-by: Copilot <x>") == "Co-authored-by: Copilot"
    assert marker_in("train the model") is None


def test_the_windows_are_the_pre_registered_ones() -> None:
    assert GROUPS["A"].window == GROUPS["B"].window == "2025-06-01..2026-12-19"
    assert GROUPS["C"].window == "2019-01-01..2022-10-31"  # before ChatGPT's release


def _item(sha: str, message: str, repo: str = "o/r") -> dict[str, Any]:
    return {"sha": sha, "commit": {"message": message}, "repository": {"full_name": repo}}


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> None:
    items = [
        _item("1", "train model\n\nCo-Authored-By: Claude <noreply@anthropic.com>"),
        _item("2", "train model"),
        _item("3", "train model\n\nCo-authored-by: Copilot <x>"),
    ]
    monkeypatch.setattr(agent_scan, "gh", lambda path: {"items": items})
    monkeypatch.setattr(agent_scan.time, "sleep", lambda s: None)


def test_group_a_keeps_only_marked_commits_and_each_commit_once(fake_search) -> None:
    found = list(agent_scan.commits(GROUPS["A"]))

    assert [(sha, marker) for _, sha, marker in found] == [
        ("1", "Co-Authored-By: Claude"),
        ("3", "Co-authored-by: Copilot"),
    ]


def test_groups_b_and_c_drop_every_marked_commit(fake_search) -> None:
    assert [sha for _, sha, _ in agent_scan.commits(GROUPS["B"])] == ["2"]
    assert [sha for _, sha, _ in agent_scan.commits(GROUPS["C"])] == ["2"]


def test_only_added_python_files_outside_tests_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    files = [
        {"filename": "train.py", "status": "added", "raw_url": "u1"},
        {"filename": "nb/model.ipynb", "status": "added", "raw_url": "u2"},
        {"filename": "old.py", "status": "modified", "raw_url": "u3"},
        {"filename": "tests/test_model.py", "status": "added", "raw_url": "u4"},
        {"filename": "README.md", "status": "added", "raw_url": "u5"},
    ]
    monkeypatch.setattr(agent_scan, "gh", lambda path: {"files": files})

    assert [p for p, _ in agent_scan.added_ml_files("o/r", "1")] == ["train.py", "nb/model.ipynb"]
