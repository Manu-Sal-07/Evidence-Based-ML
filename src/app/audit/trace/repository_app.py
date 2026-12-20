"""Let a repository's own `app` package coexist with edml's (ADR-035 follow-up).

edml's code lives in a top-level package called `app`, and so do many Flask, FastAPI and
agent-written projects. With `--root` (ADR-033) both are on `sys.path` and edml's wins, because
its hooks import it first, so `from app.ml import CATEGORIES` reached edml's `app.ml` and failed
(1 of ADR-035's 120 audits).

The fix merges the two packages instead of choosing one. For `app`, and for every edml package
under it that is already imported and that the repository also has, the repository's folder goes
**first** on that package's `__path__`. Its submodules then win, and edml's are still found for
any name the repository lacks. The repository's `__init__.py` is run in that package's namespace
the first time user code asks for a name the package lacks (`from app import create_app`), so it
runs when the user's code would have run it, never at install time. `app.audit` is never merged:
it is the hooks themselves.

Runs only in the sandbox, only in repository mode (`EDML_REPOSITORY_ROOT`), and only on code the
repository's owner wrote (ADR-016).
"""

from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

#: Set by the container entry in repository mode; read where user code runs.
ROOT_ENV = "EDML_REPOSITORY_ROOT"
_PROTECTED = "app.audit"


def _lazy_init(module: ModuleType, init: Path) -> None:
    """Run the repository's `__init__.py` into `module` on the first missing name."""
    done = False
    previous = module.__dict__.get("__getattr__")

    def __getattr__(name: str) -> Any:  # noqa: N807 - the module-level hook's own name
        nonlocal done
        if not done:
            done = True
            code = compile(init.read_text(encoding="utf-8"), str(init), "exec")
            exec(code, module.__dict__)  # noqa: S102 - the repository's own code, in the sandbox
            if name in module.__dict__ and module.__dict__[name] is not __getattr__:
                return module.__dict__[name]
        if previous is not None:
            return previous(name)
        raise AttributeError(f"module {module.__name__!r} has no attribute {name!r}")

    module.__getattr__ = __getattr__  # type: ignore[method-assign]


def merge_repository_app(root: str | os.PathLike[str] | None = None) -> list[str]:
    """Merge the repository's `app/` into edml's `app`. Returns the packages merged."""
    root = root if root is not None else os.environ.get(ROOT_ENV)
    if not root:
        return []
    own = Path(root) / "app"
    if not own.is_dir():
        return []
    import app

    with contextlib.suppress(ImportError):  # edml's own packages first, so they are merged
        import app.ml  # noqa: F401
    merged = []
    for name, module in sorted(sys.modules.items()):
        if not (name == "app" or name.startswith("app.")) or name.startswith(_PROTECTED):
            continue
        path = getattr(module, "__path__", None)
        folder = own.joinpath(*name.split(".")[1:])
        if path is None or not folder.is_dir() or str(folder) in path:
            continue
        path.insert(0, str(folder))
        if (folder / "__init__.py").is_file():
            _lazy_init(module, folder / "__init__.py")
        merged.append(name)
    del app
    return merged
