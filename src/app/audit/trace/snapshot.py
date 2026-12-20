"""A filtered, read-only snapshot of a repository for the trace sandbox (ADR-033).

The parent only copies bytes: nothing here imports, executes or unpickles repository content
(ADR-015). Three rules carry the security weight:

* **Deny-list:** version control, secret-looking files and bulk directories never enter the
  sandbox. A deny-list can miss a secret with an unusual name; that residual risk is accepted
  in ADR-033 and the threat model.
* **Symlinks are never followed.** Inside a container a link resolves in the container's own
  namespace, so a bind mount was safe; a *copy* that followed links would pull host files in.
* **All or nothing:** over a cap the snapshot fails, because a partial copy silently drops
  files -- the staging bug ADR-032 found.
"""

from __future__ import annotations

import fnmatch
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

MAX_BYTES = 200 * 1024 * 1024
MAX_FILES = 20_000

#: Directory names never descended into.
DENY_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", ".ssh", ".aws", ".azure", ".gcloud",
        "node_modules", ".venv", "venv", "__pycache__", ".ipynb_checkpoints",
    }
)  # fmt: skip
#: File-name patterns never copied, matched case-insensitively against the name alone.
DENY_FILES = (
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*",
    "credentials*.json", "*secret*", ".netrc", ".pypirc", ".npmrc",
)  # fmt: skip


class SnapshotTooLarge(Exception):  # noqa: N818 - reads as the condition it reports
    """The repository is over a cap. The audit is UNVERIFIABLE, never run on a partial copy."""


@dataclass
class SnapshotReport:
    files: int = 0
    bytes: int = 0
    skipped_links: list[str] = field(default_factory=list)


def _denied(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatchcase(low, pattern) for pattern in DENY_FILES)


def snapshot(
    root: Path,
    out: Path,
    *,
    max_bytes: int = MAX_BYTES,
    max_files: int = MAX_FILES,
    code_only: bool = False,
) -> SnapshotReport:
    """Copy `root` into the new directory `out`, filtered. Raises `SnapshotTooLarge`.

    `code_only` keeps just `.py` files: the analysis container imports the repository's
    classes to unpickle a capture, and never reads its data."""
    root, out = root.resolve(), out.resolve()
    if out == root or root in out.parents:
        raise ValueError("the snapshot must not be written inside the repository")
    report = SnapshotReport()
    out.mkdir(parents=True)
    for here, dirs, files in os.walk(root, followlinks=False):
        base = Path(here)
        rel_base = base.relative_to(root)
        kept = []
        for d in sorted(dirs):
            if (base / d).is_symlink():
                report.skipped_links.append((rel_base / d).as_posix())
            elif d not in DENY_DIRS:
                kept.append(d)
        dirs[:] = kept
        for name in sorted(files):
            src = base / name
            if src.is_symlink():
                report.skipped_links.append((rel_base / name).as_posix())
                continue
            if _denied(name) or not src.is_file() or (code_only and src.suffix != ".py"):
                continue
            report.files += 1
            report.bytes += src.stat().st_size
            if report.files > max_files:
                raise SnapshotTooLarge(f"over {max_files} files")
            if report.bytes > max_bytes:
                raise SnapshotTooLarge(f"over {max_bytes} bytes")
            dest = out / rel_base / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    return report
