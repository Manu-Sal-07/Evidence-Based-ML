"""The trace container must create the cache directories its own image points libraries at.

The image sets MPLCONFIGDIR=/tmp/mpl and three Jupyter dirs under /tmp, and the sandbox
mounts a *fresh* tmpfs over /tmp -- so nothing created at build time survives to run time,
and matplotlib finds its config dir missing on every single audit.

That is not cosmetic. The warning matplotlib prints goes to **stdout**, and stdout is what
`identify_claimed_score` reads the notebook's reported score out of. A library writing into
the channel a measurement is parsed from is the same class of defect as week 5's harness
errors recorded as results.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.audit.trace import container_entry


def test_it_creates_every_directory_the_env_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in container_entry.CACHE_DIR_VARS:
        monkeypatch.setenv(var, str(tmp_path / var.lower()))

    container_entry._make_cache_dirs()

    for var in container_entry.CACHE_DIR_VARS:
        assert (tmp_path / var.lower()).is_dir(), f"{var} was not created"


def test_mplconfigdir_is_covered() -> None:
    """Named explicitly: it is the one whose absence reaches stdout."""
    assert "MPLCONFIGDIR" in container_entry.CACHE_DIR_VARS


def test_an_unset_variable_is_skipped_not_guessed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in container_entry.CACHE_DIR_VARS:
        monkeypatch.delenv(var, raising=False)

    container_entry._make_cache_dirs()  # must not raise

    assert list(tmp_path.iterdir()) == []


def test_a_nested_path_is_created_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in container_entry.CACHE_DIR_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "a" / "b" / "mpl"))

    container_entry._make_cache_dirs()

    assert (tmp_path / "a" / "b" / "mpl").is_dir()


def test_an_uncreatable_path_degrades_instead_of_failing_the_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warning must not become an unrunnable notebook.

    matplotlib has its own fallback to a temporary directory; losing the cache costs
    import time, while raising here would lose the audit.
    """
    for var in container_entry.CACHE_DIR_VARS:
        monkeypatch.delenv(var, raising=False)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("i am a file", encoding="utf-8")
    monkeypatch.setenv("MPLCONFIGDIR", str(blocker / "mpl"))

    container_entry._make_cache_dirs()  # must not raise


def test_the_image_and_this_list_agree() -> None:
    """A dir added to the Dockerfile's ENV and not here is silently uncreated."""
    dockerfile = (Path(__file__).resolve().parents[2] / "deploy" / "trace.Dockerfile").read_text(
        encoding="utf-8"
    )
    for var in container_entry.CACHE_DIR_VARS:
        assert f"{var}=/tmp/" in dockerfile, (
            f"{var} is created at run time but the image does not point anything at a "
            "tmpfs path -- one of the two has moved"  # noqa: S108
        )
