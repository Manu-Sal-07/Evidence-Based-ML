"""ADR-033: the filtered, read-only snapshot of a repository that the trace sandbox sees."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.audit.trace.snapshot import SnapshotTooLarge, snapshot


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel, text in {
        "notebooks/eda.ipynb": "{}",
        "data/raw.csv": "a,b\n1,2\n",
        "src/__init__.py": "",
        "src/features.py": "def f(): ...",
        "train.py": "print(1)",
    }.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return root


def test_snapshot_copies_the_project(tmp_path: Path) -> None:
    out = tmp_path / "snap"
    report = snapshot(_repo(tmp_path), out)

    assert (out / "data/raw.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"
    assert (out / "src/features.py").exists() and (out / "notebooks/eda.ipynb").exists()
    assert report.files == 5


@pytest.mark.parametrize(
    "secret",
    [
        ".git/config", ".env", ".env.local", "keys/id_rsa", "deploy/server.pem", "tls/app.key",
        "credentials.json", "gcp/credentials-prod.json", "config/db_secret.yaml",
        ".ssh/known_hosts", ".aws/credentials", ".netrc", ".pypirc", ".npmrc",
    ],
)  # fmt: skip
def test_snapshot_excludes_git_and_secret_files(tmp_path: Path, secret: str) -> None:
    root = _repo(tmp_path)
    (root / secret).parent.mkdir(parents=True, exist_ok=True)
    (root / secret).write_text("token=abc", encoding="utf-8")

    snapshot(root, tmp_path / "snap")

    assert not (tmp_path / "snap" / secret).exists()


@pytest.mark.parametrize(
    "bulk", ["node_modules/x/index.js", ".venv/lib/a.py", "src/__pycache__/f.pyc"]
)
def test_snapshot_skips_bulk_directories(tmp_path: Path, bulk: str) -> None:
    root = _repo(tmp_path)
    (root / bulk).parent.mkdir(parents=True, exist_ok=True)
    (root / bulk).write_text("x", encoding="utf-8")

    snapshot(root, tmp_path / "snap")

    assert not (tmp_path / "snap" / bulk).exists()


def test_snapshot_never_follows_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "home" / ".ssh" / "id_ed25519"
    outside.parent.mkdir(parents=True)
    outside.write_text("PRIVATE", encoding="utf-8")
    root = _repo(tmp_path)
    os.symlink(outside, root / "data" / "linked.csv")
    os.symlink(outside.parent, root / "linkdir", target_is_directory=True)

    report = snapshot(root, tmp_path / "snap")

    assert not (tmp_path / "snap" / "data" / "linked.csv").exists()
    assert not (tmp_path / "snap" / "linkdir").exists()
    assert sorted(report.skipped_links) == ["data/linked.csv", "linkdir"]


def test_snapshot_over_cap_is_unverifiable_not_partial(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    with pytest.raises(SnapshotTooLarge, match="bytes"):
        snapshot(root, tmp_path / "snap", max_bytes=10)
    with pytest.raises(SnapshotTooLarge, match="files"):
        snapshot(root, tmp_path / "snap2", max_files=2)


def test_snapshot_refuses_to_write_inside_the_repository(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    with pytest.raises(ValueError, match="inside"):
        snapshot(root, root / "snap")
