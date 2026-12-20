"""Which files in a repository actually *run* a training pipeline (ADR-035).

Agent-written repositories rarely keep a pipeline in one file. The model is trained inside a
function (`def train_model(df)`, `class ConversionModel.train`) in one module, and something else
calls it: a notebook, a `__main__` script, another module. Running the module that defines the
training does nothing, so edml must start from the file that calls it, with the whole repository
mounted (ADR-033). The hooks then trace the training wherever it lives.

Everything here is static and deterministic: `ast` over the repository's own files, nothing
imported or executed. Name matching is by bare name, a heuristic: a call to `train` matches any
function or method called `train` in the files the entry point imports.
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

#: An entry point's code, with the repository code it imports, must show all of these.
_ML_IMPORT = re.compile(r"^\s*(from|import)\s+(sklearn|xgboost|lightgbm|catboost)\b", re.M)
_SPLIT = re.compile(
    r"\btrain_test_split\b|\b(Stratified|Group)?K?Fold\b|\bcross_val(_score|idate|_predict)?\b"
    r"|\bShuffleSplit\b|\bTimeSeriesSplit\b|\.split\("
)
_METRIC = re.compile(
    r"\b(accuracy|balanced_accuracy|roc_auc|average_precision|f1|precision|recall|r2|"
    r"matthews_corrcoef)_score\b|\bmean_(squared|absolute)_error\b|\blog_loss\b"
    r"|\bclassification_report\b|\.score\("
)
_READ = re.compile(
    r"\bread_(csv|excel|parquet|json|table|pickle|feather)\s*\(|\bnp\.load\s*\(|\bloadtxt\s*\("
)
#: Preferred names, in order (ADR-034's rule, kept).
NAME_ORDER = ("train", "main", "pipeline", "run", "model")
_SKIP_DIRS = ("test", "tests", "site-packages", ".venv", "venv", "node_modules", ".git")


@dataclass(frozen=True)
class EntryPoint:
    path: str
    #: Repository files the entry point reaches by import, itself included.
    reaches: tuple[str, ...]
    #: Why it qualifies: the called name that trains, or "fits at top level".
    trains_via: str
    #: Command-line arguments it cannot run without (argparse positionals, `required=True`,
    #: `click.argument`, `sys.argv[n]`). edml never invents them (ADR-014), so such a file is
    #: ranked last and never chosen to run.
    needs_arguments: tuple[str, ...] = ()


@dataclass
class _Module:
    path: str
    code: str
    tree: ast.Module | None
    imports: set[str] = field(default_factory=set)


def code_of(raw: str, *, notebook: bool) -> str:
    """A notebook's code cells, IPython magics and shell lines blanked; a script as is."""
    if not notebook:
        return raw
    try:
        cells = json.loads(raw).get("cells", [])
    except (ValueError, AttributeError):
        return ""
    lines: list[str] = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        text = "".join(source) if isinstance(source, list) else str(source)
        lines += ["" if ln.lstrip().startswith(("%", "!")) else ln for ln in text.splitlines()]
    return "\n".join(lines)


def _parse(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError):
        return None


def _module_names(path: str) -> list[str]:
    """Every dotted name a file can be imported by: from the root, and from any parent folder
    put on sys.path (`src/` layouts, a script's own folder)."""
    parts = path[: -len(".py")].split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return [".".join(parts[i:]) for i in range(len(parts)) if parts[i:]]


def _imported(tree: ast.Module, path: str) -> set[str]:
    """Dotted names the file imports; relative imports resolved against its package."""
    names: set[str] = set()
    package = posixpath.dirname(path).replace("/", ".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".") if package else []
                up = up[: len(up) - (node.level - 1)] if node.level > 1 else up
                base = ".".join([*up, base] if base else up)
            if base:
                names.add(base)
                names.update(f"{base}.{a.name}" for a in node.names)
    return names


def _index(modules: Mapping[str, _Module]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for path in modules:
        if path.endswith(".py"):
            for name in _module_names(path):
                index.setdefault(name, []).append(path)
    return index


def _resolve(name: str, importer: str, index: dict[str, list[str]]) -> str | None:
    """The repository file an import names. A file beside the importer wins, then the one
    whose path is shortest (closest to the root); `None` for a third-party module."""
    hits = index.get(name)
    if not hits:
        return None
    here = posixpath.dirname(importer)
    near = [h for h in hits if posixpath.dirname(h) == here]
    return min(near or hits, key=lambda h: (len(h), h))


def _closure(start: str, modules: Mapping[str, _Module], index: dict[str, list[str]]) -> list[str]:
    seen, todo = [start], [start]
    while todo:
        current = modules[todo.pop()]
        for name in sorted(current.imports):
            target = _resolve(name, current.path, index)
            if target is not None and target not in seen:
                seen.append(target)
                todo.append(target)
    return seen


def _called_names(node: ast.AST) -> set[str]:
    called: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            func = sub.func
            if isinstance(func, ast.Name):
                called.add(func.id)
            elif isinstance(func, ast.Attribute):
                called.add(func.attr)
    return called


def _definitions(tree: ast.Module) -> dict[str, ast.AST]:
    """Functions, classes and methods by bare name."""
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            found.setdefault(node.name, node)
    return found


def _trainers(trees: list[ast.Module]) -> set[str]:
    """Names whose body fits a model, directly or through other such names (to a fixpoint)."""
    bodies: dict[str, set[str]] = {}
    trainers: set[str] = set()
    for tree in trees:
        for name, node in _definitions(tree).items():
            calls = _called_names(node)
            bodies.setdefault(name, set()).update(calls)
            if "fit" in calls:
                trainers.add(name)
    trainers.discard("fit")
    changed = True
    while changed:
        grown = {n for n, calls in bodies.items() if calls & trainers} - trainers - {"fit"}
        changed = bool(grown)
        trainers |= grown
    # A class trains if a method it defines does; calling the class makes an instance whose
    # method is then called by name, which the bare-name match above already covers.
    return trainers


_INERT = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _top_level_code(tree: ast.Module) -> list[ast.stmt]:
    """What runs when the file runs: everything but imports, definitions and docstrings."""
    return [
        node
        for node in tree.body
        if not isinstance(node, _INERT)
        and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
    ]


def _trains_via(tree: ast.Module, trainers: set[str]) -> str | None:
    top = _top_level_code(tree)
    called = set().union(*(_called_names(n) for n in top)) if top else set()
    if "fit" in called:
        return "fits at top level"
    hits = sorted(called & trainers)
    return f"calls {hits[0]}()" if hits else None


def _required_arguments(tree: ast.Module) -> tuple[str, ...]:
    """The arguments a file cannot run without, read from its own argument parsing."""
    needed: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "sys.argv":
            index = node.slice
            if isinstance(index, ast.Constant) and isinstance(index.value, int) and index.value:
                needed.append(f"sys.argv[{index.value}]")
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        keywords = {k.arg: k.value for k in node.keywords if k.arg}
        first = node.args[0] if node.args else None
        name = (
            first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else ""
        )
        if node.func.attr == "add_argument" and name:
            nargs = keywords.get("nargs")
            optional_nargs = isinstance(nargs, ast.Constant) and nargs.value in ("?", "*")
            required = keywords.get("required")
            if name.startswith("-"):
                if isinstance(required, ast.Constant) and required.value is True:
                    needed.append(name)
            elif not optional_nargs and "default" not in keywords:
                needed.append(name)
        elif node.func.attr == "argument" and ast.unparse(node.func.value) == "click" and name:
            if "default" not in keywords and not (
                isinstance(keywords.get("required"), ast.Constant)
                and keywords["required"].value is False  # type: ignore[attr-defined]
            ):
                needed.append(name)
    return tuple(dict.fromkeys(needed))


def _skipped(path: str) -> bool:
    parts = path.lower().split("/")
    return any(p in _SKIP_DIRS or p.startswith("test_") for p in parts) or parts[-1].startswith(
        "test_"
    )


def _rank(entry: EntryPoint) -> tuple[bool, int, int, str]:
    name = posixpath.basename(entry.path).lower()
    prefix = next((i for i, p in enumerate(NAME_ORDER) if name.startswith(p)), len(NAME_ORDER))
    return bool(entry.needs_arguments), prefix, len(entry.path), entry.path


def find_entry_points(files: Mapping[str, str]) -> list[EntryPoint]:
    """Every file that, run as its author would run it, trains and evaluates a model on data.

    `files` maps a repository-relative POSIX path (`.py` or `.ipynb`) to its raw text. Returned
    in ADR-034's order (preferred name prefix, then shortest path, then alphabetical), except
    that every entry point needing command-line arguments comes after every one that does not.
    """
    modules: dict[str, _Module] = {}
    for path, raw in files.items():
        if not path.endswith((".py", ".ipynb")):
            continue
        code = code_of(raw, notebook=path.endswith(".ipynb"))
        tree = _parse(code)
        module = _Module(path, code, tree)
        if tree is not None:
            module.imports = _imported(tree, path)
        modules[path] = module
    index = _index(modules)
    found: list[EntryPoint] = []
    for path, module in modules.items():
        if module.tree is None or _skipped(path) or not _top_level_code(module.tree):
            continue
        reach = _closure(path, modules, index)
        trees = [t for t in (modules[p].tree for p in reach) if t is not None]
        via = _trains_via(module.tree, _trainers(trees))
        if via is None:
            continue
        code = "\n".join(modules[p].code for p in reach)
        if all(p.search(code) for p in (_ML_IMPORT, _SPLIT, _METRIC, _READ)):
            found.append(EntryPoint(path, tuple(reach), via, _required_arguments(module.tree)))
    return sorted(found, key=_rank)


#: Bounds on what `repository_files` reads: code only, as ADR-033's snapshot would see it.
MAX_CODE_FILES = 2000
MAX_CODE_BYTES = 2 * 1024 * 1024


def repository_files(root: Path) -> dict[str, str]:
    """The repository's `.py` and `.ipynb` files as text, behind the snapshot's deny-list."""
    import os

    from app.audit.trace.snapshot import DENY_DIRS, _denied

    files: dict[str, str] = {}
    for here, dirs, names in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in DENY_DIRS)
        for name in sorted(names):
            path = Path(here) / name
            if (
                name.endswith((".py", ".ipynb"))
                and not _denied(name)
                and not path.is_symlink()
                and path.stat().st_size <= MAX_CODE_BYTES
            ):
                files[path.relative_to(root).as_posix()] = path.read_text(
                    encoding="utf-8", errors="replace"
                )
                if len(files) >= MAX_CODE_FILES:
                    return files
    return files
