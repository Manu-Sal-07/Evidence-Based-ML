"""A folder the sandbox user cannot read is refused up front, with the fix in the message.

Found when the Docker tests first ran on Linux CI: pytest's 0700 tmp_path became a
PermissionError inside the container, reported as UNVERIFIABLE.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.audit.trace import docker_runner


class _Fake(type(Path())):  # type: ignore[misc]
    mode = 0o755

    def stat(self, *, follow_symlinks: bool = True) -> SimpleNamespace:  # type: ignore[override]
        return SimpleNamespace(st_mode=self.mode)


def _path(name: str, mode: int) -> Path:
    path = _Fake(name)
    path.mode = mode
    return path


@pytest.fixture
def posix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_runner.os, "name", "posix")


@pytest.mark.usefixtures("posix")
def test_a_private_folder_is_refused_with_the_chmod_to_run() -> None:
    reason = docker_runner.unreadable_by_sandbox(_path("proj", 0o700), _path("nb.ipynb", 0o644))
    assert reason is not None and "chmod o+rx" in reason


@pytest.mark.usefixtures("posix")
def test_a_private_notebook_is_refused() -> None:
    reason = docker_runner.unreadable_by_sandbox(_path("proj", 0o755), _path("nb.ipynb", 0o600))
    assert reason is not None and "chmod o+r " in reason


@pytest.mark.usefixtures("posix")
def test_a_normal_folder_passes() -> None:
    assert docker_runner.unreadable_by_sandbox(_path("p", 0o755), _path("n", 0o644)) is None


def test_hosts_that_do_not_enforce_modes_are_not_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(docker_runner.os, "name", "nt")
    assert docker_runner.unreadable_by_sandbox(_path("p", 0o700), _path("n", 0o600)) is None
