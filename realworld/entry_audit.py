"""Audit each sampled repository's entry point with the whole repository mounted (ADR-034).

    uv run python -m realworld.entry_audit build              # candidates, rule, draw, clones
    uv run python -m realworld.entry_audit run --workers 4    # audit every built case

`build` lists each repository's tree at the commit ADR-030 sampled, downloads its code files
(raw.githubusercontent.com, not the rate-limited API), picks one entry point by ADR-034's fixed
rule, draws up to 40 per group, and fetches each drawn repository at that commit into the
ignored `realworld/cases/repo-*`. `run` audits them in Docker with `--root` (ADR-033).
"""

from __future__ import annotations

import argparse
import json
import posixpath
import random
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from typing import Any

from app.audit.trace.snapshot import DENY_DIRS, MAX_BYTES, _denied
from realworld.agent_scan import SKIP_PATH, gh, rows_of
from realworld.available import missing_from_image
from realworld.discover import NEEDS_NETWORK, SPLITS
from realworld.github_audit import _READ
from realworld.leak_patterns import code_of, scan

HERE = Path(__file__).parent
CASES = HERE / "cases"
OUT = HERE / "results" / "entry_audit"
PER_GROUP = 40
MAX_CODE_FILES = 300
MAX_CODE_BYTES = 2 * 1024 * 1024
NAME_ORDER = ("train", "main", "pipeline", "run", "model")


def is_candidate(code: str) -> bool:
    """ADR-034: an ML pipeline with an evaluation edml can correct, that reads data."""
    return scan(code).qualifies and bool(SPLITS.search(code)) and bool(_READ.search(code))


def choose(paths: list[str]) -> str | None:
    """The fixed rule: preferred name prefix in order, then shortest path, then alphabetical."""

    def rank(path: str) -> tuple[int, int, str]:
        name = posixpath.basename(path).lower()
        prefix = next((i for i, p in enumerate(NAME_ORDER) if name.startswith(p)), len(NAME_ORDER))
        return prefix, len(path), path

    return min(paths, key=rank) if paths else None


def snapshot_bytes(tree: dict[str, int]) -> int:
    """Bytes ADR-033's snapshot would copy: the deny-list applied to the tree's paths."""
    total = 0
    for path, size in tree.items():
        parts = path.split("/")
        if not any(p in DENY_DIRS for p in parts[:-1]) and not _denied(parts[-1]):
            total += size
    return total


def own_modules(tree: dict[str, int]) -> set[str]:
    """Top-level names the repository itself provides: `x.py` or a directory `x/`."""
    names = set()
    for path in tree:
        for part in path.split("/")[:-1]:
            names.add(part)
        if path.endswith(".py"):
            names.add(posixpath.basename(path)[:-3])
    return names


def _code_paths(tree: dict[str, int]) -> list[str]:
    paths = [
        p for p, size in tree.items()
        if p.endswith((".py", ".ipynb")) and size <= MAX_CODE_BYTES
        and not any(s in p.lower() for s in SKIP_PATH)
        and not any(part in DENY_DIRS for part in p.split("/"))
    ]  # fmt: skip
    return sorted(paths)[:MAX_CODE_FILES]


def _raw(repo: str, sha: str, path: str) -> str | None:
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{urllib.parse.quote(path)}"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - GitHub raw URL
            return response.read(MAX_CODE_BYTES).decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - one unreadable file is skipped
        return None


def case_id(group: str, repo: str, sha: str) -> str:
    return f"repo-{group.lower()}-" + sha256(f"{repo}@{sha}".encode()).hexdigest()[:16]


def screen_repo(group: str, repo: str, sha: str) -> dict[str, Any]:
    """Screen once; the result is kept, so an interrupted build resumes where it stopped."""
    done = OUT / "screened" / f"{case_id(group, repo, sha)}.json"
    if done.exists():
        return dict(json.loads(done.read_text(encoding="utf-8")))
    record = _screen(group, repo, sha)
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(record), encoding="utf-8")
    return record


def _screen(group: str, repo: str, sha: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "group": group,
        "repo": repo,
        "sha": sha,
        "id": case_id(group, repo, sha),
    }
    try:
        tree = gh(f"repos/{repo}/git/trees/{sha}?recursive=1")
    except RuntimeError:
        return record | {"excluded": "repository tree unavailable"}
    sizes = {t["path"]: t.get("size", 0) for t in tree.get("tree", []) if t["type"] == "blob"}
    if snapshot_bytes(sizes) > MAX_BYTES:
        return record | {"excluded": "repository over the 200 MB snapshot cap"}
    code_dir = OUT / "code" / record["id"]
    candidates: dict[str, str] = {}
    paths = _code_paths(sizes)
    with ThreadPoolExecutor(16) as pool:
        for path, raw in zip(paths, pool.map(lambda p: _raw(repo, sha, p), paths), strict=True):
            if raw is None:
                continue
            code = code_of(raw, notebook=path.endswith(".ipynb"))
            if is_candidate(code):
                candidates[path] = code
                # a hashed name: a repository path can pass Windows' 260-character limit
                code_dir.mkdir(parents=True, exist_ok=True)
                name = sha256(path.encode()).hexdigest()[:16] + posixpath.splitext(path)[1]
                (code_dir / name).write_text(raw, encoding="utf-8")
    record["candidates"] = sorted(candidates)
    entry = choose(sorted(candidates))
    if entry is None:
        return record | {"excluded": "no entry-point candidate"}
    record["entry"] = entry
    code = candidates[entry]
    if NEEDS_NETWORK.search(code):
        return record | {"excluded": "entry point needs the network"}
    missing = sorted(missing_from_image(code) - own_modules(sizes))
    if missing:
        return record | {"excluded": "library not in the image: " + ", ".join(missing[:3])}
    return record


def _clone(record: dict[str, Any]) -> str | None:
    """Fetch the repository at its commit, nothing more. Returns a reason on failure."""
    dest = CASES / record["id"] / "repo"
    if (dest / ".git").exists():
        return None
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{record['repo']}.git"
    steps = [
        ["git", "init", "-q"],
        ["git", "config", "core.longpaths", "true"],
        ["git", "fetch", "-q", "--depth", "1", url, record["sha"]],
        ["git", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"],
    ]
    for step in steps:
        done = subprocess.run(step, cwd=dest, capture_output=True, text=True, check=False)  # noqa: S603
        if done.returncode != 0:
            return f"clone failed: {done.stderr.strip()[-200:]}"
    return None


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for group in "ABC":
        seen: dict[str, str] = {}
        for row in rows_of(group)[:300]:
            seen.setdefault(row["repo"], row["sha"])  # the first sampled commit per repository
        for n, (repo, sha) in enumerate(seen.items(), 1):
            records.append(screen_repo(group, repo, sha))
            if n % 25 == 0:
                print(f"{group}: screened {n}/{len(seen)}", flush=True)
    rng = random.Random(34)  # noqa: S311 - a reproducible draw, not a secret
    for group in "ABC":
        eligible = [r for r in records if r["group"] == group and "excluded" not in r]
        if len(eligible) > PER_GROUP:
            drawn = {r["id"] for r in rng.sample(eligible, PER_GROUP)}
            for r in eligible:
                if r["id"] not in drawn:
                    r["excluded"] = "not drawn"
    for record in records:
        if "excluded" not in record and (why := _clone(record)):
            record["excluded"] = why
    (OUT / "cases.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    for group in "ABC":
        counts = Counter(r.get("excluded", "BUILT") for r in records if r["group"] == group)
        print(group, dict(counts.most_common(10)))


def audit_case(record: dict[str, Any], repeats: int) -> dict[str, Any]:
    """One audit in its own process. A crash is a record, never raised."""
    from app.audit.api import run_audit
    from realworld.audit import _runners

    started = time.monotonic()
    root = CASES / record["id"] / "repo"
    try:
        result = run_audit(root / record["entry"], repeats=repeats, **_runners(root))
        data = result.model_dump(mode="json")
    except Exception as exc:  # noqa: BLE001 - a stranger's code may fail in any way at all
        data = {"verdict": "HARNESS_ERROR", "error": f"{type(exc).__name__}: {exc}"[:500],
                "traceback_tail": traceback.format_exc()[-1500:]}  # fmt: skip
    data["seconds"] = round(time.monotonic() - started, 1)
    return data


def run(workers: int, repeats: int, out: Path = OUT) -> None:
    records = json.loads((out / "cases.json").read_text(encoding="utf-8"))
    git = ["git", "rev-parse", "--short", "HEAD"]
    commit = subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603, S607
    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)
    todo = [
        r for r in records if "excluded" not in r and not (results / f"{r['id']}.json").exists()
    ]
    print(f"{len(todo)} repositories, {workers} in parallel, code at {commit}", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(audit_case, r, repeats): r for r in todo}
        for future in as_completed(futures):
            record = futures[future]
            data = future.result() | {"edml_commit": commit, "entry": record["entry"]}
            (results / f"{record['id']}.json").write_text(
                json.dumps(data, indent=1), encoding="utf-8"
            )
            print(
                f"{record['id']} {record['entry']}: {data.get('verdict')} {data['seconds']}s",
                flush=True,
            )


def main() -> int:
    # A repository path may hold any character; Windows' console codepage cannot print them all.
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "run"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    build() if args.command == "build" else run(args.workers, args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
