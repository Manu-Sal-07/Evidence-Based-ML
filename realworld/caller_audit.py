"""ADR-035: audit the file that *calls* a repository's training, whole repository mounted.

    uv run python -m realworld.caller_audit build              # code, entry points, draw, clones
    uv run python -m realworld.caller_audit run --workers 4    # audit every built case

Same repositories and commits as ADR-034, so its clones in `realworld/cases/` are reused. The
entry rule is `app.audit.entry_points.find_entry_points`, the one `edml audit FOLDER` uses.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from typing import Any

from app.audit.entry_points import find_entry_points
from app.audit.trace.snapshot import MAX_BYTES
from realworld.agent_scan import gh, rows_of
from realworld.available import missing_from_image
from realworld.discover import NEEDS_NETWORK
from realworld.entry_audit import (
    HERE,
    _clone,
    _code_paths,
    _raw,
    case_id,
    own_modules,
    run,
    snapshot_bytes,
)

OUT = HERE / "results" / "caller_audit"
PER_GROUP = 40


def _code(repo: str, sha: str, cid: str, sizes: dict[str, int]) -> dict[str, str]:
    """Every code file within ADR-034's caps, kept under hashed names with an index."""
    store = OUT / "code" / cid
    index_file = store / "index.json"
    if index_file.exists():
        index = json.loads(index_file.read_text(encoding="utf-8"))
        return {p: (store / h).read_text(encoding="utf-8") for p, h in index.items()}
    paths = _code_paths(sizes)
    files: dict[str, str] = {}
    with ThreadPoolExecutor(16) as pool:
        for path, raw in zip(paths, pool.map(lambda p: _raw(repo, sha, p), paths), strict=True):
            if raw is not None:
                files[path] = raw
    store.mkdir(parents=True, exist_ok=True)
    index = {p: sha256(p.encode()).hexdigest()[:16] for p in files}
    for path, name in index.items():
        (store / name).write_text(files[path], encoding="utf-8")
    index_file.write_text(json.dumps(index), encoding="utf-8")
    return files


def _screen(group: str, repo: str, sha: str) -> dict[str, Any]:
    cid = case_id(group, repo, sha)
    record: dict[str, Any] = {"group": group, "repo": repo, "sha": sha, "id": cid}
    try:
        tree = gh(f"repos/{repo}/git/trees/{sha}?recursive=1")
    except RuntimeError:
        return record | {"excluded": "repository tree unavailable"}
    sizes = {t["path"]: t.get("size", 0) for t in tree.get("tree", []) if t["type"] == "blob"}
    if snapshot_bytes(sizes) > MAX_BYTES:
        return record | {"excluded": "repository over the 200 MB snapshot cap"}
    files = _code(repo, sha, cid, sizes)
    entries = find_entry_points(files)
    record["entry_points"] = [e.path for e in entries]
    if not entries:
        return record | {"excluded": "no entry point"}
    entry = entries[0]
    record |= {"entry": entry.path, "trains_via": entry.trains_via, "reaches": list(entry.reaches)}
    code = "\n".join(files[p] for p in entry.reaches if p.endswith(".py"))
    if entry.path.endswith(".ipynb"):
        from realworld.leak_patterns import code_of

        code += "\n" + code_of(files[entry.path], notebook=True)
    if NEEDS_NETWORK.search(code):
        return record | {"excluded": "entry point needs the network"}
    missing = sorted(missing_from_image(code) - own_modules(sizes))
    if missing:
        return record | {"excluded": "library not in the image: " + ", ".join(missing[:3])}
    return record


def screen_repo(group: str, repo: str, sha: str) -> dict[str, Any]:
    done = OUT / "screened" / f"{case_id(group, repo, sha)}.json"
    if done.exists():
        return dict(json.loads(done.read_text(encoding="utf-8")))
    record = _screen(group, repo, sha)
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(record), encoding="utf-8")
    return record


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for group in "ABC":
        seen: dict[str, str] = {}
        for row in rows_of(group)[:300]:
            seen.setdefault(row["repo"], row["sha"])
        for n, (repo, sha) in enumerate(seen.items(), 1):
            records.append(screen_repo(group, repo, sha))
            if n % 25 == 0:
                print(f"{group}: screened {n}/{len(seen)}", flush=True)
    rng = random.Random(35)  # noqa: S311 - a reproducible draw, not a secret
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
        print(group, dict(counts.most_common(8)))


def main() -> int:
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["build", "run"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    build() if args.command == "build" else run(args.workers, args.repeats, OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
