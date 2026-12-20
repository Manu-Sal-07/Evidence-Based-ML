"""Audit GitHub ML files with the data committed beside them, in parallel (ADR-032).

    uv run python -m realworld.github_audit build              # eligibility + case folders
    uv run python -m realworld.github_audit run --workers 4    # audit every built case

`build` reads ADR-030's cached files (`realworld.agent_scan`), keeps those whose data is in the
repository inside the file's own directory, downloads that data from raw.githubusercontent.com,
and lays each case out under the ignored `realworld/cases/gh-*`. It writes
`results/github_audit/cases.json` with every file's eligibility and, if excluded, why.
`run` audits the built cases in Docker, N at a time; one JSON per case, a crash is a record.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import random
import re
import subprocess
import time
import traceback
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from realworld.agent_scan import cached, gh, rows_of
from realworld.available import missing_from_image
from realworld.discover import NEEDS_NETWORK, SPLITS, SUPERVISED_METRIC
from realworld.leak_patterns import code_of

HERE = Path(__file__).parent
CASES = HERE / "cases"
OUT = HERE / "results" / "github_audit"
PER_GROUP = 40
MAX_FILE = 100 * 2**20
MAX_TOTAL = 200 * 2**20

#: A data read and its first argument, literal or not.
_READ = re.compile(
    r"\b(?:read_csv|read_excel|read_parquet|read_json|read_table|read_pickle|loadtxt|np\.load)"
    r"\s*\(\s*(?P<arg>[^,)\n]*)"
)
_LITERAL = re.compile(r"""^[rR]?(['"])(?P<path>[^'"{}]+)\1$""")


def data_paths(code: str) -> tuple[list[str], str | None]:
    """The literal data paths a file reads, or the reason it cannot be resolved statically."""
    paths: list[str] = []
    for read in _READ.finditer(code):
        literal = _LITERAL.match(read.group("arg").strip())
        if literal is None:
            return [], "a data read without a literal path"
        paths.append(literal.group("path"))
    return (paths, None) if paths else ([], "reads no data file")


def resolve(file_path: str, data_path: str) -> str | None:
    """Repository path of `data_path` read from `file_path`'s directory, or None if it leaves
    that directory (the sandbox mounts only the notebook's own directory, ADR-005)."""
    if data_path.startswith(("/", "\\", "http:", "https:")) or re.match(r"^[A-Za-z]:", data_path):
        return None
    rel = posixpath.normpath(data_path.replace("\\", "/"))
    if rel == ".." or rel.startswith("../"):
        return None
    return posixpath.normpath(posixpath.join(posixpath.dirname(file_path), rel))


def screen(row: dict[str, Any], code: str) -> tuple[list[tuple[str, str]], list[str], str | None]:
    """(local path, repository path) data pairs, imports the image lacks, or why excluded.

    An import the image lacks may be the repository's own code, which only its tree can tell,
    so it is returned for `check` rather than judged here."""
    if NEEDS_NETWORK.search(code):
        return [], [], "needs the network"
    if not (SPLITS.search(code) and SUPERVISED_METRIC.search(code)):
        return [], [], "no held-out evaluation to correct"
    paths, why = data_paths(code)
    if why:
        return [], [], why
    pairs = []
    for p in paths:
        repo_path = resolve(row["path"], p)
        if repo_path is None:
            return [], [], "data outside the file's directory"
        pairs.append((posixpath.normpath(p.replace("\\", "/")), repo_path))
    return pairs, sorted(missing_from_image(code)), None


def local_modules(
    file_path: str, names: list[str], tree: dict[str, int]
) -> tuple[list[tuple[str, str]], str | None]:
    """The repository's own modules among `names`, as files to copy beside the code. A name
    that is not in the repository is a missing library; one outside the file's directory
    cannot be mounted (ADR-005)."""
    here = posixpath.dirname(file_path)
    files: list[tuple[str, str]] = []
    for name in names:
        module = posixpath.join(here, f"{name}.py")
        package = posixpath.join(here, name) + "/"
        found = [p for p in tree if p == module or (p.startswith(package) and p.endswith(".py"))]
        if found:
            files += [(posixpath.relpath(p, here or "."), p) for p in found]
        elif any(p == f"{name}.py" or p.endswith(f"/{name}.py") or f"{name}/" in p for p in tree):
            return [], "repository code outside the file's directory"
        else:
            return [], f"library not in the image: {name}"
    return files, None


def check(record: dict[str, Any], tree: dict[str, int]) -> str | None:
    """Everything the case needs exists and fits. Sets `record["files"]`."""
    if any(repo_path not in tree for _, repo_path in record["data"]):
        return "data file not in the repository"
    modules, why = local_modules(record["path"], record["missing"], tree)
    if why:
        return why
    sizes = [tree[repo_path] for _, repo_path in record["data"]]
    if max(sizes) > MAX_FILE or sum(sizes) > MAX_TOTAL:
        return "data too large"
    record["files"] = record["data"] + modules
    return None


def _tree(repo: str, sha: str) -> dict[str, int]:
    tree = gh(f"repos/{repo}/git/trees/{sha}?recursive=1")
    return {t["path"]: t.get("size", 0) for t in tree.get("tree", []) if t["type"] == "blob"}


def _raw(repo: str, sha: str, path: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - GitHub raw URL
        return response.read(MAX_FILE + 1)


def case_id(row: dict[str, Any]) -> str:
    return "gh-" + row["group"].lower() + "-" + cached(row).name


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records, eligible = [], {g: [] for g in "ABC"}
    trees: dict[tuple[str, str], dict[str, int] | None] = {}
    for group in "ABC":
        for row in rows_of(group)[:300]:
            code = code_of(cached(row).read_text(encoding="utf-8"),
                           notebook=row["path"].endswith(".ipynb"))  # fmt: skip
            record = {k: row[k] for k in ("group", "repo", "sha", "path")} | {"id": case_id(row)}
            records.append(record)
            record["data"], record["missing"], why = screen(row, code)
            if why is None:
                key = (row["repo"], row["sha"])
                if key not in trees:
                    try:
                        trees[key] = _tree(*key)
                    except RuntimeError:
                        trees[key] = None
                tree = trees[key]
                why = "repository tree unavailable" if tree is None else check(record, tree)
            if why is None:
                eligible[group].append(record)
            else:
                record["excluded"] = why
    rng = random.Random(32)  # noqa: S311 - a reproducible draw, not a secret
    for items in eligible.values():
        if len(items) > PER_GROUP:
            drawn = {id(r) for r in rng.sample(items, PER_GROUP)}
            for r in items:
                if id(r) not in drawn:
                    r["excluded"] = "not drawn"
    for record in records:
        if "excluded" not in record and (why := _lay_out(record)):
            record["excluded"] = why
    (OUT / "cases.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    for group in "ABC":
        counts = Counter(r.get("excluded", "BUILT") for r in records if r["group"] == group)
        print(group, dict(counts.most_common(12)))


def _lay_out(record: dict[str, Any]) -> str | None:
    """Download the code, its data and its local modules at their relative paths."""
    folder = CASES / record["id"]
    folder.mkdir(parents=True, exist_ok=True)
    suffix = ".ipynb" if record["path"].endswith(".ipynb") else ".py"
    (folder / f"notebook{suffix}").write_bytes(cached(record).read_bytes())
    for local, repo_path in record["files"]:
        blob = _raw(record["repo"], record["sha"], repo_path)
        if blob.startswith(b"version https://git-lfs"):
            return "data stored in Git LFS"
        target = folder / local
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    return None


def audit_case(case: str, repeats: int) -> dict[str, Any]:
    """One audit in its own process. A crash is a record, never raised."""
    from app.audit.api import run_audit
    from realworld.audit import _runners

    started = time.monotonic()
    notebook = next((CASES / case).glob("notebook.*"))
    try:
        data = run_audit(notebook, repeats=repeats, **_runners()).model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001 - a stranger's code may fail in any way at all
        data = {"verdict": "HARNESS_ERROR", "error": f"{type(exc).__name__}: {exc}"[:500],
                "traceback_tail": traceback.format_exc()[-1500:]}  # fmt: skip
    data["seconds"] = round(time.monotonic() - started, 1)
    return data


def run(workers: int, repeats: int) -> None:
    records = json.loads((OUT / "cases.json").read_text(encoding="utf-8"))
    git = ["git", "rev-parse", "--short", "HEAD"]
    commit = subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603, S607
    results = OUT / "results"
    results.mkdir(parents=True, exist_ok=True)
    todo = [
        r["id"]
        for r in records
        if "excluded" not in r and not (results / f"{r['id']}.json").exists()
    ]
    print(f"{len(todo)} cases, {workers} in parallel, code at {commit}", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(audit_case, case, repeats): case for case in todo}
        for future in as_completed(futures):
            case = futures[future]
            data = future.result() | {"edml_commit": commit}
            (results / f"{case}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
            print(f"{case}: {data.get('verdict')} {data['seconds']}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "run"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.command == "build":
        build()
    else:
        run(args.workers, args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
