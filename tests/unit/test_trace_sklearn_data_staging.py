"""ADR-022: a notebook that calls `fetch_openml()` cannot reach the network under
--network=none. A case that pins its data ships the cache at /input/.sklearn-data, and
container_entry copies it into the writable tmpfs before the notebook runs.

The no-op case matters most: every audit today does not pin data, so this must cost nothing
and change nothing when the directory is absent.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.audit.trace import container_entry as ce


@pytest.fixture
def dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    input_dir, sklearn_dir = tmp_path / "input", tmp_path / "sklearn-out"
    input_dir.mkdir()
    monkeypatch.setattr(ce, "INPUT_DIR", input_dir)
    monkeypatch.setattr(ce, "SKLEARN_DATA_DIR", sklearn_dir)
    return input_dir, sklearn_dir


def test_absent_directory_is_a_no_op(dirs: tuple[Path, Path]) -> None:
    input_dir, sklearn_dir = dirs

    ce._stage_sklearn_data()  # must not raise

    assert not sklearn_dir.exists()


def test_a_pinned_cache_is_copied_into_the_writable_tmpfs(dirs: tuple[Path, Path]) -> None:
    input_dir, sklearn_dir = dirs
    cache = input_dir / ce.SKLEARN_DATA_DIRNAME / "openml" / "data"
    cache.mkdir(parents=True)
    (cache / "554.gz").write_bytes(b"pretend-mnist-bytes")

    ce._stage_sklearn_data()

    assert (sklearn_dir / "openml" / "data" / "554.gz").read_bytes() == b"pretend-mnist-bytes"


def test_symlinks_are_skipped(dirs: tuple[Path, Path]) -> None:
    """/input is untrusted content; a link there could name anything."""
    input_dir, sklearn_dir = dirs
    cache = input_dir / ce.SKLEARN_DATA_DIRNAME
    cache.mkdir(parents=True)
    secret = input_dir.parent / "secret.txt"
    secret.write_text("do not copy me", encoding="utf-8")
    try:
        (cache / "link").symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("this platform does not allow creating symlinks unprivileged")

    ce._stage_sklearn_data()

    assert not (sklearn_dir / "link").exists()


def test_staging_is_bounded(dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    input_dir, sklearn_dir = dirs
    monkeypatch.setattr(ce, "MAX_SKLEARN_DATA_BYTES", 10)
    cache = input_dir / ce.SKLEARN_DATA_DIRNAME
    cache.mkdir(parents=True)
    (cache / "small.gz").write_bytes(b"ok")
    (cache / "zzz-big.gz").write_bytes(b"x" * 1000)

    ce._stage_sklearn_data()

    assert (sklearn_dir / "small.gz").exists()
    assert not (sklearn_dir / "zzz-big.gz").exists()


def test_a_copy_failure_is_swallowed(
    dirs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A notebook must fail on its own terms -- a real error -- not on our staging code."""
    input_dir, sklearn_dir = dirs
    cache = input_dir / ce.SKLEARN_DATA_DIRNAME
    cache.mkdir(parents=True)
    (cache / "x.gz").write_bytes(b"data")

    def boom(*a: object, **k: object) -> None:
        raise OSError("tmpfs full")

    monkeypatch.setattr("shutil.copy2", boom)

    ce._stage_sklearn_data()  # must not raise


def test_the_dirname_is_dotted_so_it_cannot_collide_with_a_notebook() -> None:
    assert ce.SKLEARN_DATA_DIRNAME.startswith(".")


def test_the_target_dir_matches_the_image_env_var() -> None:
    """ce.SKLEARN_DATA_DIR and the Dockerfile's SCIKIT_LEARN_DATA must name the same path,
    or the notebook looks for data somewhere nothing was copied to."""
    dockerfile = (Path(__file__).resolve().parents[2] / "deploy" / "trace.Dockerfile").read_text(
        encoding="utf-8"
    )
    assert f"SCIKIT_LEARN_DATA={ce.SKLEARN_DATA_DIR.as_posix()}" in dockerfile
