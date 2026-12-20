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


# --- the analysis container imports the repository's classes (ADR-034 found the gap) -------


def test_the_analysis_container_gets_the_code_read_only_after_app(tmp_path: Path) -> None:
    from app.audit.analysis.runner import DockerAnalysisRunner

    runner = DockerAnalysisRunner(root=tmp_path)
    runner.code_dirs = ("src",)
    cmd = runner._command("n", tmp_path, tmp_path, "replay", tmp_path / "code")

    assert f"type=bind,source={tmp_path / 'code'},target=/repo,readonly" in cmd
    assert "PYTHONPATH=/app:/repo:/repo/src" in cmd
    assert cmd.index("--env") < cmd.index("--entrypoint")


def test_without_a_root_the_analysis_container_is_unchanged(tmp_path: Path) -> None:
    from app.audit.analysis.runner import DockerAnalysisRunner

    cmd = DockerAnalysisRunner()._command("n", tmp_path, tmp_path, "replay")

    assert not any("/repo" in part for part in cmd)


def test_the_code_snapshot_holds_only_python_and_never_secrets(tmp_path: Path) -> None:
    from app.audit.trace.snapshot import snapshot

    root = tmp_path / "r"
    (root / "src").mkdir(parents=True)
    (root / "src" / "m.py").write_text("x = 1", encoding="utf-8")
    (root / "data.csv").write_text("a\n1", encoding="utf-8")
    (root / "secret_keys.py").write_text("K = 1", encoding="utf-8")

    snapshot(root, tmp_path / "out", code_only=True)

    kept = sorted(
        p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*.*")
    )
    assert kept == ["src/m.py"]


def test_the_environment_tells_the_analyst_the_targets_folder(tmp_path: Path) -> None:
    from app.audit.analysis.runner import DockerAnalysisRunner
    from app.audit.environments import DockerEnvironments

    analyst = DockerAnalysisRunner(root=tmp_path)

    class _Tracer:
        def run(self, target: Path, seed_offset: int = 0) -> object:
            return type("T", (), {"ok": True, "timed_out": False})()

    env = DockerEnvironments(root=tmp_path, tracers=[_Tracer()], analysts=[analyst])  # type: ignore[list-item]
    (tmp_path / "src").mkdir()
    env.run(tmp_path / "src" / "train.py")

    assert analyst.code_dirs == ("src",)


def test_the_kernel_imports_edml_with_the_notebook_folder_off_the_path() -> None:
    from app.audit.trace.notebook_runner import _setup_cell_source

    source = _setup_cell_source(Path("/output/trace.json"))

    assert source.index("_edml_sys.path[:] = [p for p") < source.index("from app.audit.trace")
    assert source.rstrip().endswith("del _edml_sys, _edml_path")
