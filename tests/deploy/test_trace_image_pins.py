"""The trace image's four install layers must stay equivalent to one.

`deploy/trace.Dockerfile` installs its dependencies in four `pip install` layers so a
build that dies mid-download resumes at the group that failed instead of restarting
~150 MB (it failed twice that way). pip resolves each command independently, so the
groups are only equivalent to a single install because every layer is constrained by
`deploy/trace-requirements.txt`.

That makes two new ways to be wrong, and neither shows up as a build failure -- the
image just quietly carries a different version than the one the audit's numbers were
measured against, which is precisely the reproducibility claim ADR-017 rests on:

* a package pinned in a `RUN` line but absent from the constraint file, so nothing
  stops a later layer resolving it differently;
* a version in a `RUN` line that disagrees with the constraint file, which pip
  reports as an unsatisfiable requirement -- but only for the layer that has it.

These are text checks on purpose: they run in unit CI, with no Docker and no network.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "deploy" / "trace.Dockerfile"
REQUIREMENTS = ROOT / "deploy" / "trace-requirements.txt"

#: A quoted package as the Dockerfile writes it. Usually a bare name ("pandas"): one
#: Dockerfile builds both images (ADR-027), so the version comes from whichever
#: constraint file the build passes in. An exact pin ("pandas==2.3.3") is still matched,
#: so one that disagrees with the constraint file is caught.
PINNED = re.compile(r'"([A-Za-z][A-Za-z0-9._-]*)(?:==([^"]+))?"')
#: An install line. `install-pinned` is the wrapper that makes vendored wheels
#: authoritative (deploy/install-pinned); a bare `pip install` would skip that and is
#: therefore also matched, so adding one cannot escape these checks.
INSTALL = re.compile(r"\b(install-pinned|pip install)\b")


def constraints() -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, version = line.partition("==")
        assert version, f"{line!r} is not an exact pin; the image must be reproducible"
        pins[name.strip().lower()] = version.strip()
    return pins


def dockerfile_pins() -> dict[str, str | None]:
    """Pins named in `pip install` lines, which may span continuations."""
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    found: dict[str, str | None] = {}
    for line in text.splitlines():
        if not INSTALL.search(line):
            continue
        for name, version in PINNED.findall(line):
            found[name.lower()] = version or None
    return found


def test_every_installed_package_is_constrained() -> None:
    pins = constraints()
    extra = sorted(set(dockerfile_pins()) - set(pins))
    assert not extra, (
        f"installed but not in trace-requirements.txt: {extra}. Nothing then stops a "
        "later layer resolving them to a different version."
    )


def test_installed_versions_match_the_constraint_file() -> None:
    pins = constraints()
    mismatched = {
        name: (version, pins[name])
        for name, version in dockerfile_pins().items()
        if version is not None and name in pins and pins[name] != version
    }
    assert not mismatched, f"Dockerfile vs constraint file disagree: {mismatched}"


#: Pinned only so a layer that pulls them in as a dependency gets a fixed version. Each
#: arrives with the package named beside it; nothing else may sit in the constraint file
#: without an install line.
TRANSITIVE = {
    "plotly": "catboost",
    "et-xmlfile": "openpyxl",
    "cramjam": "fastparquet",
    "fsspec": "fastparquet",
}


def test_every_constrained_package_is_actually_installed() -> None:
    """A pin nobody installs is a lie about what the image contains."""
    installed = dockerfile_pins()
    assert set(TRANSITIVE.values()) <= set(installed), "a transitive pin lost its parent"
    unused = sorted(set(constraints()) - set(installed) - set(TRANSITIVE))
    assert not unused, (
        f"pinned in trace-requirements.txt but installed by no layer: {unused}. "
        "Either install them or drop the pin; a constraint alone installs nothing."
    )


def test_every_install_layer_is_constrained() -> None:
    """A layer that escapes PIP_CONSTRAINT is the drift this file exists to stop."""
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    assert "PIP_CONSTRAINT=/tmp/requirements.txt" in text, (
        "the constraint file is what makes four install commands equivalent to one"
    )
    for line in text.splitlines():
        if not INSTALL.search(line):
            continue
        assert "--no-deps" not in line, (
            "--no-deps would skip transitive dependencies the constraint cannot add back"
        )


@pytest.mark.parametrize("package", ["matplotlib", "seaborn"])
def test_the_libraries_real_notebooks_import_are_present(package: str) -> None:
    """Week 6: eight public notebooks all returned UNVERIFIABLE on a missing matplotlib.

    The image had set MPLBACKEND and MPLCONFIGDIR for a package it never installed, and
    none of the six golden fixtures plot, so nothing exercised it. Assert the install,
    not the env var.
    """
    assert package in dockerfile_pins()


def test_dependency_layers_go_through_the_vendoring_wrapper() -> None:
    """A bare `pip install` would silently prefer the index over a vendored wheel.

    Measured: with /wheels fully populated and only PIP_FIND_LINKS set, pip read pandas'
    metadata from the local wheel and then downloaded the 12.4 MB wheel anyway, at
    20.6 kB/s, while the log read as though the vendor set was in use throughout.
    `deploy/install-pinned` switches to --no-index when a wheel is present, so a package
    missing from the vendor set fails the build instead of coming off the network.
    """
    text = DOCKERFILE.read_text(encoding="utf-8").replace("\\\n", " ")
    layers = [line for line in text.splitlines() if INSTALL.search(line) and "RUN" in line]
    assert layers, "no dependency install layers found; this test has lost its subject"
    for line in layers:
        assert "install-pinned" in line, (
            f"{line.strip()[:80]!r} installs with bare pip, so a vendored wheel is only a "
            "suggestion. Use install-pinned."
        )


def test_the_vendoring_wrapper_fails_closed() -> None:
    """Vendored wheels are authoritative or absent -- never merely available."""
    script = (ROOT / "deploy" / "install-pinned").read_text(encoding="utf-8")
    assert "--no-index" in script, (
        "without --no-index a wheel in /wheels is one candidate among the index's, and "
        "pip may take either"
    )
    assert "set -eu" in script, "a failed install must fail the layer"
