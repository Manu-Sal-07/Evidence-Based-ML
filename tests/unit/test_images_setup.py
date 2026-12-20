"""`edml setup` builds the sandbox images from the installed package, publishing nothing."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.audit import images


def test_the_context_matches_what_the_dockerfile_copies(tmp_path: Path) -> None:
    context = images.build_context(tmp_path / "ctx")

    dockerfile = (context / "deploy" / "trace.Dockerfile").read_text(encoding="utf-8")
    for line in dockerfile.splitlines():
        if line.startswith("COPY ") and "${" not in line:
            source = line.split()[-2]
            assert (context / source).exists(), f"{source} is missing from the build context"
    assert (context / "deploy" / "trace-requirements-legacy.txt").is_file()
    assert not list(context.rglob("__pycache__"))
    assert list((context / "deploy" / "wheels").iterdir()) == []


def test_vendored_wheels_are_copied_in(tmp_path: Path) -> None:
    wheels = tmp_path / "w"
    wheels.mkdir()
    (wheels / "numpy-2.0.2-cp312-cp312-manylinux2014_x86_64.whl").write_bytes(b"x")
    (wheels / "notes.txt").write_text("ignored", encoding="utf-8")

    context = images.build_context(tmp_path / "ctx", wheels)

    assert [p.name for p in (context / "deploy" / "wheels").iterdir()] == [
        "numpy-2.0.2-cp312-cp312-manylinux2014_x86_64.whl"
    ]


def test_both_images_are_built_with_the_repositorys_own_commands(tmp_path: Path) -> None:
    dev, legacy = images.build_commands(tmp_path)

    assert dev[-1] == str(tmp_path) and "evidence-driven-ml-trace:dev" in dev
    assert "PYTHON_VERSION=3.11" in legacy and "evidence-driven-ml-trace:legacy" in legacy
    assert len(images.build_commands(tmp_path, legacy=False)) == 1


def test_setup_runs_each_build_and_stops_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from typer.testing import CliRunner

    from app.audit import cli

    ran: list[list[str]] = []

    def fake_run(command: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        ran.append(command)
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr("shutil.which", lambda name: "docker")
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = CliRunner().invoke(cli.app, ["setup"])

    assert result.exit_code != 0 and len(ran) == 1 and "build failed" in result.output
