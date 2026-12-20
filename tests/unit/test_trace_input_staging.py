"""The notebook must run somewhere writable.

/input is a read-only bind mount (ADR-005) and nbclient runs a notebook with its own
directory as the working directory. So `plt.savefig("images/fig.png")` -- the most ordinary
line in a real notebook -- failed with `OSError: [Errno 30] Read-only file system: 'images'`,
and three of the first five real notebooks were recorded UNVERIFIABLE for it. The verdict
blamed the notebook for a property of our mount, which is the recurring defect of this whole
week: a harness limitation arriving disguised as a result.

Staging copies rather than just moving the working directory, because a notebook may read a
sibling file by relative path *and* write one; moving the cwd alone fixes the write and
breaks the read.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.audit.trace import container_entry as ce


@pytest.fixture
def staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    src, work = tmp_path / "input", tmp_path / "work"
    src.mkdir()
    monkeypatch.setattr(ce, "INPUT_DIR", src)
    monkeypatch.setattr(ce, "WORK_DIR", work)
    return src, work


def test_the_notebook_is_staged_into_a_writable_directory(staged: tuple[Path, Path]) -> None:
    src, work = staged
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")

    out = ce._stage_input(src / "nb.ipynb")

    assert out == work / "nb.ipynb"
    assert out.read_text(encoding="utf-8") == "{}"
    # The point of the whole exercise: the directory the notebook runs in accepts a write.
    (out.parent / "images").mkdir()
    (out.parent / "images" / "fig.png").write_bytes(b"x")


def test_sibling_files_travel_with_it(staged: tuple[Path, Path]) -> None:
    """A notebook that reads `data/train.csv` relative to itself must still find it."""
    src, work = staged
    (src / "data").mkdir()
    (src / "data" / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")

    ce._stage_input(src / "nb.ipynb")

    assert (work / "data" / "train.csv").read_text(encoding="utf-8") == "a,b\n1,2\n"


def test_symlinks_are_skipped_not_followed(staged: tuple[Path, Path]) -> None:
    """/input is untrusted content; a link there could name anything."""
    src, work = staged
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")
    secret = src.parent / "secret.txt"
    secret.write_text("do not copy me", encoding="utf-8")
    try:
        (src / "link.txt").symlink_to(secret)
    except (OSError, NotImplementedError):
        pytest.skip("this platform does not allow creating symlinks unprivileged")

    ce._stage_input(src / "nb.ipynb")

    assert not (work / "link.txt").exists()


def test_staging_is_bounded(staged: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    """A large input directory must not fill the tmpfs before the run even starts."""
    src, work = staged
    monkeypatch.setattr(ce, "MAX_STAGE_BYTES", 100)
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")
    (src / "zzz-big.bin").write_bytes(b"x" * 5000)

    ce._stage_input(src / "nb.ipynb")

    assert (work / "nb.ipynb").exists()
    # Over budget: linked to the read-only original, so it is readable but not copied.
    assert (work / "zzz-big.bin").is_symlink()
    assert (work / "zzz-big.bin").read_bytes() == b"x" * 5000


def test_a_data_file_after_an_oversized_one_is_still_staged(
    staged: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-032: test.csv fit, train.csv did not, and staging stopped -- the script then ran
    without train.csv beside it."""
    src, work = staged
    monkeypatch.setattr(ce, "MAX_STAGE_BYTES", 100)
    (src / "nb.py").write_text("x", encoding="utf-8")
    (src / "test.csv").write_bytes(b"t" * 50)
    (src / "train.csv").write_bytes(b"r" * 500)

    assert ce._stage_input(src / "nb.py") == work / "nb.py"
    assert (work / "test.csv").read_bytes() == b"t" * 50
    assert (work / "train.csv").read_bytes() == b"r" * 500


def test_a_failure_to_stage_falls_back_to_the_read_only_path(
    staged: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only run is still better than no run.

    The notebook then fails on its own terms, which is the only kind of failure worth
    recording against it.
    """
    src, _ = staged
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")

    def no(*a: object, **k: object) -> None:
        raise OSError("tmpfs full")

    monkeypatch.setattr(Path, "mkdir", no)

    assert ce._stage_input(src / "nb.ipynb") == src / "nb.ipynb"


def test_a_missing_target_is_returned_unchanged(staged: tuple[Path, Path]) -> None:
    """Never invent a staged path that does not exist; the caller reports the real one."""
    src, _ = staged

    assert ce._stage_input(src / "absent.ipynb") == src / "absent.ipynb"


@pytest.mark.parametrize("dirname", [".venv", "venv", ".git", "node_modules", "__pycache__"])
def test_environments_and_vcs_folders_are_never_staged(
    staged: tuple[Path, Path], dirname: str
) -> None:
    """Running edml from a project folder with a `.venv` stalled for 10+ minutes staging it."""
    src, work = staged
    (src / dirname / "lib").mkdir(parents=True)
    (src / dirname / "lib" / "big.py").write_text("x", encoding="utf-8")
    (src / "pkg" / dirname).mkdir(parents=True)
    (src / "pkg" / dirname / "y.py").write_text("y", encoding="utf-8")
    (src / "pkg" / "kept.py").write_text("k", encoding="utf-8")
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")

    ce._stage_input(src / "nb.ipynb")

    assert not (work / dirname).exists() and not (work / "pkg" / dirname).exists()
    assert (work / "pkg" / "kept.py").read_text(encoding="utf-8") == "k"
