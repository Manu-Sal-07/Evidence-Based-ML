"""ADR-033: repository mode, without Docker. The container side is in
tests/integration/test_docker_repository_mount.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from app.audit.cli import app
from app.audit.trace import container_entry as ce
from app.audit.trace import docker_runner as dr


@pytest.mark.parametrize("ok", ["nb.ipynb", "notebooks/eda.ipynb", "a/b/train.py"])
def test_a_relative_target_inside_the_repository_is_accepted(ok: str) -> None:
    assert ce._safe_name(ok, repository=True) == ok


@pytest.mark.parametrize("bad", ["../x.py", "a/../../x.py", "/etc/passwd", "..", "a\\b.py"])
def test_a_target_that_leaves_the_input_is_refused(bad: str) -> None:
    with pytest.raises(SystemExit):
        ce._safe_name(bad, repository=True)


def test_without_repository_mode_only_a_bare_filename_is_accepted() -> None:
    with pytest.raises(SystemExit):
        ce._safe_name("notebooks/eda.ipynb")


def test_the_repository_root_is_found_from_the_staged_target() -> None:
    assert ce._repository_root(Path("/w/notebooks/eda.ipynb"), "notebooks/eda.ipynb") == Path("/w")
    assert ce._repository_root(Path("/w/train.py"), "train.py") == Path("/w")


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "notebooks").mkdir(parents=True)
    (root / "notebooks" / "eda.ipynb").write_text("{}", encoding="utf-8")
    (root / ".env").write_text("TOKEN=x", encoding="utf-8")
    return root


def test_the_snapshot_not_the_repository_is_mounted(tmp_path: Path, monkeypatch) -> None:
    root, seen = _repo(tmp_path), {}

    def fake(self, name, source, target, out, seed_offset):
        seen.update(source=source, target=target, env=(source / ".env").exists(),
                    command=self._command(name, source, target, out, seed_offset))  # fmt: skip
        return dr._ContainerResult(ok=False, timed_out=False, error="stub", stdout="")

    monkeypatch.setattr(dr.DockerTraceRunner, "_run_container", fake)
    dr.DockerTraceRunner(root=root, work_dir=tmp_path).run(root / "notebooks" / "eda.ipynb")

    assert seen["target"] == "notebooks/eda.ipynb"
    assert seen["source"] != root.resolve() and not seen["env"]
    assert "--repository" in seen["command"]
    assert f"source={seen['source']},target=/input,readonly" in " ".join(seen["command"])
    assert not seen["source"].exists(), "the snapshot is deleted after the run"


def test_without_root_the_mount_is_unchanged(tmp_path: Path) -> None:
    target = tmp_path / "nb.ipynb"
    command = dr.DockerTraceRunner()._command("n", target.parent, target.name, tmp_path, 0)
    assert "--repository" not in command
    assert f"source={tmp_path},target=/input,readonly" in " ".join(command)


def test_a_repository_over_the_cap_is_refused_not_partly_mounted(
    tmp_path: Path, monkeypatch
) -> None:
    root = _repo(tmp_path)
    monkeypatch.setattr(
        dr, "snapshot", lambda *a, **k: (_ for _ in ()).throw(dr.SnapshotTooLarge("over 1 bytes"))
    )
    monkeypatch.setattr(dr.DockerTraceRunner, "_run_container", lambda *a, **k: pytest.fail("ran"))

    trace = dr.DockerTraceRunner(root=root, work_dir=tmp_path).run(root / "notebooks" / "eda.ipynb")

    assert not trace.ok and "repository snapshot refused" in (trace.error or "")


def test_a_target_outside_the_root_is_an_error(tmp_path: Path) -> None:
    other = tmp_path / "x.ipynb"
    other.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="not inside"):
        dr.DockerTraceRunner(root=_repo(tmp_path)).run(other)


def test_the_cli_needs_docker_for_root(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    result = CliRunner().invoke(
        app, ["audit", str(root / "notebooks" / "eda.ipynb"), "--root", str(root)]
    )
    assert result.exit_code != 0 and "--root needs --docker" in result.output
