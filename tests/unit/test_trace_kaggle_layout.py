"""Kaggle's directory layout inside the trace container (ADR-022, amended).

A Kaggle notebook reads `/kaggle/input/<source>/train.csv` and writes `/kaggle/working/...` by
absolute path. The user's code is never rewritten (ADR-014), so the image links those paths to
`.kaggle-input` beside the notebook (read in place, read-only) and to a tmpfs directory.

The staging test is the one that would have bitten: input staging copies files in sorted order
under a byte budget and stops at the first file over it. Dotted names sort before the notebook,
so a data directory large enough to exhaust the budget left the *notebook* uncopied.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.audit.trace import container_entry as ce

DOCKERFILE = Path(__file__).resolve().parents[2] / "deploy" / "trace.Dockerfile"


@pytest.fixture
def staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    src, work = tmp_path / "input", tmp_path / "work"
    src.mkdir()
    monkeypatch.setattr(ce, "INPUT_DIR", src)
    monkeypatch.setattr(ce, "WORK_DIR", work)
    return src, work


@pytest.mark.parametrize("dirname", sorted(ce.DATA_DIRNAMES))
def test_data_directories_are_not_staged(staged: tuple[Path, Path], dirname: str) -> None:
    src, work = staged
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")
    (src / dirname / "comp").mkdir(parents=True)
    (src / dirname / "comp" / "train.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    out = ce._stage_input(src / "nb.ipynb")

    assert out == work / "nb.ipynb"
    assert not (work / dirname).exists()


def test_a_large_data_directory_no_longer_crowds_out_the_notebook(
    staged: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    src, work = staged
    monkeypatch.setattr(ce, "MAX_STAGE_BYTES", 100)
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")
    (src / ce.KAGGLE_INPUT_DIRNAME).mkdir()
    (src / ce.KAGGLE_INPUT_DIRNAME / "big.csv").write_bytes(b"x" * 1000)  # over budget, sorts first

    out = ce._stage_input(src / "nb.ipynb")

    assert out == work / "nb.ipynb"  # before the fix: the read-only original came back


def test_a_notebook_file_named_like_a_data_dir_inside_a_subfolder_is_still_staged(
    staged: tuple[Path, Path],
) -> None:
    """Only top-level data directories are skipped, not any path containing the name."""
    src, work = staged
    (src / "nb.ipynb").write_text("{}", encoding="utf-8")
    (src / "data" / ce.KAGGLE_INPUT_DIRNAME).mkdir(parents=True)
    (src / "data" / ce.KAGGLE_INPUT_DIRNAME / "keep.csv").write_text("1", encoding="utf-8")

    ce._stage_input(src / "nb.ipynb")

    assert (work / "data" / ce.KAGGLE_INPUT_DIRNAME / "keep.csv").exists()


def test_the_image_links_match_the_entry_point_constants() -> None:
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert f"ln -s /input/{ce.KAGGLE_INPUT_DIRNAME} /kaggle/input" in text
    assert f"ln -s {ce.KAGGLE_WORKING_DIR.as_posix()} /kaggle/working" in text


def test_the_links_are_made_before_dropping_root() -> None:
    """The rootfs is read-only at run time, so the links can only be made at build time, and
    `mkdir /kaggle` needs root."""
    text = DOCKERFILE.read_text(encoding="utf-8")

    assert text.index("ln -s /input/.kaggle-input") < text.index("USER 65534:65534")


def test_the_working_dir_is_on_the_tmpfs() -> None:
    assert re.match(r"^/tmp/", ce.KAGGLE_WORKING_DIR.as_posix())
