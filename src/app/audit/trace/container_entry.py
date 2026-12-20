"""The process that runs *inside* the trace container (ADR-017).

    python -m app.audit.trace.container_entry --target notebook.ipynb

Reads the user's file from the read-only `/input` mount, runs it under the
hooks, and writes exactly two things to `/output`: `trace.jsonl` (written by
the hooks as the run proceeds) and `result.json` (the outcome). Nothing else
leaves the container, and nothing it writes is ever unpickled by the parent.

The target name is validated to a bare filename: the launcher passes it, but
this process does not trust its own argv to be free of path tricks.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

from app.audit.trace.notebook_runner import run_notebook

INPUT_DIR = Path("/input")
#: Where the notebook actually runs. /input is a read-only bind mount, and nbclient runs a
#: notebook with its own directory as the working directory, so a notebook that does the most
#: ordinary thing in the world -- `plt.savefig("images/fig.png")` -- died with
#: `OSError: [Errno 30] Read-only file system: 'images'`. Three of the first five real
#: notebooks failed that way and were recorded as UNVERIFIABLE, blaming the notebook for a
#: property of our mount. The tmpfs is writable and discarded with the container, so the
#: input is staged into it and the run happens there.
WORK_DIR = Path("/tmp/work")  # noqa: S108 - the sandbox's own tmpfs, see deploy/trace.Dockerfile
#: A bound on staging, so a large input directory cannot fill the tmpfs before the run starts.
MAX_STAGE_BYTES = 64 * 1024 * 1024

#: ADR-022. A case that pins its data (e.g. a notebook calling `fetch_openml`) ships the cache
#: under this name, next to the notebook, so it rides the same read-only /input mount as
#: everything else. Named with a leading dot so it never collides with a notebook's own files.
SKLEARN_DATA_DIRNAME = ".sklearn-data"
#: Must equal deploy/trace.Dockerfile's SCIKIT_LEARN_DATA. Not /input/.sklearn-data directly:
#: get_data_home() calls makedirs(..., exist_ok=True) unconditionally, before any notebook asks
#: for data, so pointing it at a read-only path would raise OSError for every notebook,
#: including the ones that never touch OpenML.
SKLEARN_DATA_DIR = Path("/tmp/sklearn-data")  # noqa: S108 - the sandbox's own tmpfs
#: scikit-learn's own cache is small per dataset (mnist_784 is ~15 MB); bounded anyway, for the
#: same reason staging is: untrusted content sizing its own copy budget.
MAX_SKLEARN_DATA_BYTES = 256 * 1024 * 1024
#: ADR-022, amended: a Kaggle notebook reads `/kaggle/input/<source>/...` by absolute path, and
#: its code is never rewritten (ADR-014). The image links `/kaggle/input` to this directory
#: beside the notebook, read in place and read-only, and `/kaggle/working` to the tmpfs below --
#: see deploy/trace.Dockerfile. Absent for every non-Kaggle case, which leaves the link dangling
#: and harmless.
KAGGLE_INPUT_DIRNAME = ".kaggle-input"
KAGGLE_WORKING_DIR = Path("/tmp/kaggle-working")  # noqa: S108 - the sandbox's own tmpfs
#: Kaggle runs a notebook in /kaggle/working, and older notebooks read `../input/<source>/...`.
#: The working directory is physically KAGGLE_WORKING_DIR, so its `../input` is this path,
#: linked to the read-only data for Kaggle cases only.
KAGGLE_RELATIVE_INPUT = KAGGLE_WORKING_DIR.parent / "input"
#: Data directories beside a notebook that staging must not copy: the OpenML cache is staged by
#: `_stage_sklearn_data`, and Kaggle data is read in place. Copying them would spend
#: `MAX_STAGE_BYTES` on data before the notebook itself -- dotted names sort first, so the
#: notebook would be the file linked rather than copied.
DATA_DIRNAMES = frozenset({SKLEARN_DATA_DIRNAME, KAGGLE_INPUT_DIRNAME})
OUTPUT_DIR = Path("/output")
RESULT_NAME = "result.json"
TRACE_NAME = "trace.jsonl"
#: A notebook that prints without limit must not fill the parent's memory.
MAX_STDOUT_CHARS = 1_000_000


#: Directories the image points libraries at, under the tmpfs. The image cannot create them:
#: the sandbox mounts a *fresh* tmpfs over /tmp, so anything baked in at build time is gone
#: by the time this process starts.
CACHE_DIR_VARS = ("MPLCONFIGDIR", "JUPYTER_RUNTIME_DIR", "JUPYTER_DATA_DIR", "IPYTHONDIR")


def _make_cache_dirs() -> None:
    """Create the cache directories the image's env vars name, before anything imports.

    Without this, matplotlib finds MPLCONFIGDIR missing and prints

        /tmp/mpl is not a writable directory
        Matplotlib created a temporary cache directory at /tmp/matplotlib-xxxx ...

    on **stdout**, and that stdout is what `identify_claimed_score` parses for the
    notebook's reported score. A library's warning in the channel we read a measurement
    from is a correctness problem, not cosmetics -- and the cost is paid again every run,
    because a throwaway cache dir rebuilds the font cache each time.

    Failure is ignored deliberately: a missing cache dir degrades to matplotlib's own
    fallback, while raising here would turn a warning into an unrunnable notebook.
    """
    for var in CACHE_DIR_VARS:
        path = os.environ.get(var)
        if not path:
            continue
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
        except OSError:
            continue


def _input_files() -> list[Path]:
    """Files under /input to stage, never descending into a virtual environment, `.git`,
    `node_modules` or a credentials folder (the snapshot's `DENY_DIRS`): an audit run from a
    project folder with a `.venv` spent over 10 minutes copying 5,582 of its files."""
    from app.audit.trace.snapshot import DENY_DIRS

    found: list[Path] = []
    for here, dirs, files in os.walk(INPUT_DIR, followlinks=False):
        base = Path(here)
        top = base == INPUT_DIR
        dirs[:] = sorted(
            d for d in dirs
            if d not in DENY_DIRS and not (base / d).is_symlink()
            and not (top and d in DATA_DIRNAMES)
        )  # fmt: skip
        for d in dirs:
            (WORK_DIR / (base / d).relative_to(INPUT_DIR)).mkdir(parents=True, exist_ok=True)
        found += [base / f for f in sorted(files) if not (base / f).is_symlink()]
    return found


def _stage_input(target: Path) -> Path:
    """Copy the input directory into the writable tmpfs and return the staged target.

    Copied rather than just `chdir`-ed, because a notebook may read a sibling file by a
    relative path *and* write one; moving only the working directory would fix the write and
    break the read. Returns the original target unchanged if staging fails for any reason --
    a read-only run is still better than no run, and the notebook then fails on its own
    terms, which is the only kind of failure worth recording.

    Symlinks are skipped, not followed. /input is untrusted content and a link there could
    name anything; nothing is gained by resolving it.
    """
    try:
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        budget = MAX_STAGE_BYTES
        for src in _input_files():
            rel = src.relative_to(INPUT_DIR)
            if not src.is_file():
                continue
            size = src.stat().st_size
            (WORK_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
            if size > budget:
                # Linked, not skipped: stopping here ran a script without the train.csv beside
                # it (ADR-032). The link reads the read-only original and costs no tmpfs.
                with contextlib.suppress(OSError):
                    (WORK_DIR / rel).symlink_to(src)
                continue
            budget -= size
            shutil.copy2(src, WORK_DIR / rel)
        staged = WORK_DIR / target.relative_to(INPUT_DIR)
        return staged if staged.is_file() else target
    except OSError:
        return target


def _stage_sklearn_data() -> None:
    """Copy a pinned OpenML cache from /input/.sklearn-data into the writable tmpfs.

    A no-op when the directory is absent, which is every audit that does not pin data --
    the common case today. Failure is swallowed for the same reason `_make_cache_dirs` swallows
    it: a notebook that cannot use the pinned cache should fail on its own terms (a real
    ModuleNotFoundError-shaped failure, or a network error under --network=none), not on an
    exception in our own staging code.
    """
    source = INPUT_DIR / SKLEARN_DATA_DIRNAME
    if not source.is_dir():
        return
    try:
        budget = MAX_SKLEARN_DATA_BYTES
        for src in sorted(source.rglob("*")):
            if src.is_symlink() or not src.is_file():
                continue
            size = src.stat().st_size
            if size > budget:
                break
            budget -= size
            rel = src.relative_to(source)
            dest = SKLEARN_DATA_DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
    except OSError:
        return


def _safe_name(raw: str, *, repository: bool = False) -> str:
    """A bare filename, or with `--repository` (ADR-033) a relative path that stays inside
    /input: no absolute path, no `..` component."""
    path = PurePosixPath(raw)  # the container is Linux, whatever the host is
    if not repository and raw != path.name:
        raise SystemExit(f"target must be a bare filename, got {raw!r}")
    if raw in ("", ".", "..") or path.is_absolute() or ".." in path.parts or "\\" in raw:
        raise SystemExit(f"target must stay inside the input, got {raw!r}")
    return raw


def _write_result(ok: bool, timed_out: bool, error: str | None, stdout: str) -> None:
    (OUTPUT_DIR / RESULT_NAME).write_text(
        json.dumps(
            {"ok": ok, "timed_out": timed_out, "error": error, "stdout": stdout[:MAX_STDOUT_CHARS]}
        ),
        encoding="utf-8",
    )


def _kaggle_cwd() -> Path | None:
    """Kaggle's own working directory, for a Kaggle case only (ADR-022, amended 2026-12-17).

    A Kaggle notebook runs in /kaggle/working; one that reads `../input/<source>/file.csv`
    then reaches /kaggle/input. Without this, it ran beside its staged copy and failed with
    FileNotFoundError on data it was given. None for every other case, which keeps its
    staged directory, so a sibling file read by relative path still works.
    """
    data = INPUT_DIR / KAGGLE_INPUT_DIRNAME
    if not data.is_dir() or not KAGGLE_WORKING_DIR.is_dir():
        return None
    with contextlib.suppress(OSError):
        if not KAGGLE_RELATIVE_INPUT.exists():
            KAGGLE_RELATIVE_INPUT.symlink_to(data, target_is_directory=True)
    return KAGGLE_WORKING_DIR


def _repository_root(staged: Path, relative: str) -> Path:
    """The staged (or, if staging fell back, the read-only) copy of the repository root."""
    root = staged
    for _ in Path(relative).parts:
        root = root.parent
    return root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.audit.trace.container_entry")
    parser.add_argument("--target", required=True)
    parser.add_argument("--total-timeout", type=int, default=1800)
    parser.add_argument("--cell-timeout", type=int, default=600)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--repository", action="store_true", help="input is a repo (ADR-033)")
    args = parser.parse_args(argv)

    _make_cache_dirs()
    with contextlib.suppress(OSError):  # a notebook that needs it fails on its own terms
        KAGGLE_WORKING_DIR.mkdir(parents=True, exist_ok=True)
    _stage_sklearn_data()
    target = _stage_input(INPUT_DIR / _safe_name(args.target, repository=args.repository))
    cwd = _kaggle_cwd() or target.parent
    if args.repository:
        # The repository's packages import from its root; a script runs from there, as
        # `python train.py` does, and a notebook from its own folder, as Jupyter does.
        repo = _repository_root(target, args.target)
        # After the image's own entry (/app): a repository with its own `app/` package must
        # not shadow edml's hooks. shortcut: such a project cannot import its `app`; rename
        # edml's package if one appears in a sample.
        os.environ["PYTHONPATH"] = os.pathsep.join(
            p for p in (os.environ.get("PYTHONPATH", ""), str(repo)) if p
        )
        os.environ["EDML_REPOSITORY_ROOT"] = str(repo)  # read by repository_app, in user code
        if target.suffix == ".py":
            cwd = repo
    trace = OUTPUT_DIR / TRACE_NAME
    if target.suffix == ".ipynb":
        outcome = run_notebook(
            target,
            trace,
            cell_timeout=args.cell_timeout,
            total_timeout=args.total_timeout,
            seed_offset=args.seed_offset,
            cwd=cwd,
        )
        _write_result(outcome.ok, outcome.timed_out, outcome.error, outcome.stdout)
        return 0
    if target.suffix == ".py":
        try:
            done = subprocess.run(  # noqa: S603 - running the user's script is the purpose
                [
                    sys.executable,
                    "-P",  # cwd is the repository: its own `app/` must not shadow edml's
                    "-m",
                    "app.audit.trace.script_runner",
                    "--out",
                    str(trace),
                    "--seed-offset",
                    str(args.seed_offset),
                    str(target),
                ],
                capture_output=True,
                text=True,
                timeout=args.total_timeout,
                cwd=cwd,  # Kaggle's working dir, else the staged, writable copy
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            _write_result(
                False, True, f"the total budget of {args.total_timeout}s was exhausted", partial
            )
            return 0
        error = None
        if done.returncode != 0:
            error = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "script failed"
        _write_result(done.returncode == 0, False, error, done.stdout)
        return 0
    raise SystemExit(f"unsupported target {target.name!r}")


if __name__ == "__main__":
    raise SystemExit(main())
