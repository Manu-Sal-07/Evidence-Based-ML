"""Build the sandbox images on the user's machine: `edml setup`.

Nothing is published or pulled. The wheel carries the Dockerfile, the pins and the installer
script (copied from `deploy/` at build time, see `pyproject.toml`), and the installed `app`
package is the code the image runs, so a user builds exactly the version they installed. In a
repository checkout the same files are read from `deploy/` and `src/`.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from app.audit.environments import LEGACY_IMAGE
from app.audit.trace.docker_runner import DEFAULT_IMAGE

_HERE = Path(__file__).resolve().parent
_FILES = ("trace.Dockerfile", "trace-requirements.txt", "trace-requirements-legacy.txt")


def _image_files() -> Path:
    packaged = _HERE / "_image"
    if (packaged / "trace.Dockerfile").is_file():
        return packaged
    checkout = _HERE.parents[2] / "deploy"  # src/app/audit -> repository root
    if (checkout / "trace.Dockerfile").is_file():
        return checkout
    raise FileNotFoundError("the sandbox Dockerfile is not in this installation of edml")


def build_context(dest: Path, wheels: Path | None = None) -> Path:
    """Lay out `dest` exactly as the Dockerfile expects the repository root to look."""
    source = _image_files()
    deploy = dest / "deploy"
    (deploy / "wheels").mkdir(parents=True)  # the Dockerfile COPYs it; empty means "use PyPI"
    for name in (*_FILES, "install-pinned"):
        shutil.copyfile(source / name, deploy / name)
    for wheel in sorted(wheels.glob("*.whl")) if wheels else []:
        shutil.copyfile(wheel, deploy / "wheels" / wheel.name)
    shutil.copytree(
        _HERE.parent, dest / "src" / "app", ignore=shutil.ignore_patterns("__pycache__", "_image")
    )
    return dest


def build_commands(context: Path, *, legacy: bool = True) -> list[list[str]]:
    dockerfile = str(context / "deploy" / "trace.Dockerfile")
    commands = [["docker", "build", "-f", dockerfile, "-t", DEFAULT_IMAGE, str(context)]]
    if legacy:  # ADR-027: older notebooks run in a 2021-23 era image
        commands.append(
            [
                "docker",
                "build",
                "-f",
                dockerfile,
                "-t",
                LEGACY_IMAGE,
                "--build-arg",
                "PYTHON_VERSION=3.11",
                "--build-arg",
                "REQUIREMENTS=deploy/trace-requirements-legacy.txt",
                str(context),
            ]  # fmt: skip
        )
    return commands
