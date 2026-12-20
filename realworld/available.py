"""Which top-level modules the trace image can actually import.

A notebook that imports something the image does not have cannot be audited, and running it
anyway produces a `ModuleNotFoundError` recorded against the *notebook*. That is how eight real
notebooks came back UNVERIFIABLE for a missing matplotlib, and how a `python_environment_check`
helper or an `mglearn` import would read as the notebook defeating the tool.

So the question is answered from the image, not from a hand-written list of frameworks:

    uv run python -m realworld.available --regenerate      # needs Docker and the built image

writes `realworld/available.json`. Discovery reads that file. Regenerate it whenever
`deploy/trace.Dockerfile` changes; `--check` fails if the committed list disagrees with the
image, which is the thing worth catching in CI.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
LISTING = HERE / "available.json"

#: Run inside the image. It asks for importable *top-level module names*, which is what an
#: `import x` statement needs -- not the distribution names pip reports (`scikit-learn` installs
#: `sklearn`, `imbalanced-learn` installs `imblearn`).
#:
#: Three sources, and the third is not optional. `pkgutil.iter_modules()` does **not** list
#: namespace packages (no `__init__.py`), so the first version of this probe reported
#: `mpl_toolkits` as missing from an image where `import mpl_toolkits.mplot3d` works --
#: it is shipped by matplotlib as exactly such a package. That made the probe accuse a
#: notebook of needing something the image has, which is the failure this whole module
#: exists to prevent, arriving through the module meant to prevent it. So directory entries
#: on sys.path are scanned too, and anything that could satisfy an `import` is listed.
PROBE = (
    "import json, os, pkgutil, sys;"
    "names = {m.name for m in pkgutil.iter_modules()} | set(sys.stdlib_module_names);"
    # Namespace packages: a directory on sys.path with no __init__.py is still importable.
    "dirs = [p for p in sys.path if p and os.path.isdir(p)];"
    "names |= {e for d in dirs for e in os.listdir(d) if os.path.isdir(os.path.join(d, e))};"
    "names |= {e[:-3] for d in dirs for e in os.listdir(d) if e.endswith('.py')};"
    "print(json.dumps(sorted(n for n in names if n.isidentifier() "
    # `__future__` is the one dunder module an import statement names; dropping every `_` name
    # reported it as missing and excluded ~75 GitHub files (ADR-032 amendment).
    "and (not n.startswith('_') or n == '__future__') and not n.endswith('.dist-info'))))"
)
IMAGE = "evidence-driven-ml-trace:dev"


def from_image(image: str = IMAGE) -> list[str]:
    argv = ["docker", "run", "--rm", "--network=none", "--entrypoint", "python", image, "-c", PROBE]  # noqa: S607
    done = subprocess.run(  # noqa: S603 - fixed argv; the probe is this module's own constant
        argv,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"probe failed: {(done.stderr or done.stdout)[-300:]}")
    names: list[str] = json.loads(done.stdout.strip().splitlines()[-1])
    return names


def load() -> set[str]:
    if not LISTING.exists():
        return set()
    return set(json.loads(LISTING.read_text(encoding="utf-8"))["modules"])


def imported_modules(code: str) -> set[str]:
    """Top-level module names an `import` statement in this code would need.

    Parsed with `ast`, not matched with a regex, so `# import torch` in a comment and
    `"import torch"` in a string are not imports. Cell magics and shell escapes are dropped
    first, because they are IPython syntax and not Python, and would fail to parse.
    """
    lines: list[str] = []
    continued = False
    for line in code.splitlines():
        # A shell escape continued with a backslash (`! pip install \` then `--find-links=...`)
        # owns its following lines too; keeping them made a real Kaggle notebook unparseable.
        magic = line.lstrip().startswith(("%", "!", "?")) or line.rstrip().endswith("?")
        dropped = continued or magic
        continued = dropped and line.rstrip().endswith("\\")
        if not dropped:
            lines.append(line)
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        # Returning nothing here was a bug, not caution: `missing_from_image` read "no imports"
        # as "nothing missing", so ONE unparseable line anywhere admitted a notebook whose
        # imports were never checked -- a CatBoost notebook passed the Kaggle pilot that way.
        # Fall back to the import lines one by one. That errs towards finding an import, which
        # errs towards skipping a notebook, the direction this module exists to err in.
        return _imports_line_by_line(lines)
    return _imports_in(tree)


def _imports_in(tree: ast.AST) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


_FROM_LINE = re.compile(r"^\s*from\s+([A-Za-z_][\w.]*)\s+import\b")
_IMPORT_LINE = re.compile(r"^\s*import\s+\S")


def _imports_line_by_line(lines: list[str]) -> set[str]:
    found: set[str] = set()
    for line in lines:
        if match := _FROM_LINE.match(line):
            # Module name only: a parenthesised `from x import (` cannot parse on its own line.
            found.add(match.group(1).split(".")[0])
        elif _IMPORT_LINE.match(line):
            statement = line.strip().split(";")[0]
            try:
                found |= _imports_in(ast.parse(statement))
            except SyntaxError:
                continue
    return found


def missing_from_image(code: str, available: set[str] | None = None) -> set[str]:
    have = available if available is not None else load()
    if not have:  # no listing: cannot judge, so do not accuse the notebook
        return set()
    return {name for name in imported_modules(code) if name not in have}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if not (args.regenerate or args.check):
        print(f"{len(load())} modules in {LISTING.name}; pass --regenerate or --check")
        return 0

    names = from_image()
    if args.regenerate:
        LISTING.write_text(
            json.dumps({"image": IMAGE, "modules": names}, indent=1) + "\n", encoding="utf-8"
        )
        print(f"wrote {LISTING.name}: {len(names)} modules")
        return 0

    committed = load()
    gone = sorted(committed - set(names))
    added = sorted(set(names) - committed)
    for name in gone:
        print(f"no longer in the image: {name}")
    for name in added:
        print(f"new in the image: {name}")
    if gone or added:
        print("run --regenerate and commit the diff")
        return 1
    print(f"ok: {len(committed)} modules match the image")
    return 0


if __name__ == "__main__":
    sys.exit(main())
