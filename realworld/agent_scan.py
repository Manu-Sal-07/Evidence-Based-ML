"""Collect and scan ML files from GitHub commits, by group (ADR-030). Reads code; runs none.

    uv run python -m realworld.agent_scan            # all three groups
    uv run python -m realworld.agent_scan --group A  # one group

Uses the `gh` CLI for every API call, so the token stays with `gh` and never passes through this
code. Writes `realworld/results/agent_scan/<group>.jsonl`, one row per qualifying file: repository,
commit, path, which marker matched, and the scan. File contents are read into memory and never
written to disk, and nothing here is committed (`realworld/results/` is ignored), so no third-party
code is redistributed; the rows are enough to re-pull the sample.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from realworld.leak_patterns import code_of, scan

OUT = Path(__file__).resolve().parent / "results" / "agent_scan"

MARKERS = (
    "Co-Authored-By: Claude",
    "Generated with [Claude Code]",
    "Co-authored-by: Copilot",
    "copilot-swe-agent",
    "Co-authored-by: Cursor",
    "aider:",
    "devin-ai-integration",
    "openhands",
    "Co-authored-by: Codex",
)
KEYWORDS = (
    "sklearn", "scikit-learn", "xgboost", "lightgbm",
    "catboost", "smote", "train_test_split", "random forest",
)  # fmt: skip
TARGET = 300
PER_REPO = 3
SKIP_PATH = ("venv/", "site-packages/", "/tests/", "tests/", "test_", "_test.py")


@dataclass(frozen=True)
class Group:
    name: str
    window: str
    #: The search terms: a marker phrase (A) or nothing extra (B, C).
    markers: tuple[str, ...]
    #: Keep a commit only if its message has a marker (A) or has none (B, C).
    wants_marker: bool


GROUPS = {
    "A": Group("A", "2025-06-01..2026-12-19", MARKERS, wants_marker=True),
    "B": Group("B", "2025-06-01..2026-12-19", ("",), wants_marker=False),
    "C": Group("C", "2019-01-01..2022-10-31", ("",), wants_marker=False),
}


def gh(path: str) -> Any:
    """One API call through `gh`. Waits out a rate limit instead of failing."""
    for _ in range(14):  # 14 x 5 min outlasts the hourly core limit's reset
        done = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["gh", "api", "-H", "Accept: application/vnd.github+json", path],  # noqa: S607
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if done.returncode == 0:
            return json.loads(done.stdout)
        if "rate limit" in (done.stderr + done.stdout).lower():
            time.sleep(300)
            continue
        raise RuntimeError(f"gh api {path}: {done.stderr.strip()[:300]}")
    raise RuntimeError(f"gh api {path}: still rate limited")


def marker_in(message: str) -> str | None:
    low = message.lower()
    return next((m for m in MARKERS if m.lower() in low), None)


def commits(group: Group):
    """(repo, sha, matched marker) in search order, each commit once."""
    seen: set[str] = set()
    for keyword in KEYWORDS:
        for phrase in group.markers:
            terms = (f'"{phrase}" ' if phrase else "") + f"{keyword} committer-date:{group.window}"
            for page in range(1, 11):
                query = urllib.parse.quote(terms)
                result = gh(
                    f"search/commits?q={query}&sort=committer-date&order=desc"
                    f"&per_page=100&page={page}"
                )
                time.sleep(2.1)  # the search API allows 30 requests a minute
                items = result.get("items") or []
                for item in items:
                    sha = item["sha"]
                    if sha in seen:
                        continue
                    seen.add(sha)
                    marker = marker_in(item["commit"]["message"])
                    if (marker is not None) is group.wants_marker:
                        yield item["repository"]["full_name"], sha, marker
                if len(items) < 100:
                    break


def added_ml_files(repo: str, sha: str):
    detail = gh(f"repos/{repo}/commits/{sha}")
    for f in detail.get("files") or []:
        path = f["filename"]
        if f.get("status") != "added" or not path.endswith((".py", ".ipynb")):
            continue
        if any(s in path.lower() for s in SKIP_PATH):
            continue
        yield path, f.get("raw_url")


def fetch(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 - GitHub raw URL
            data = response.read(3_000_000)
        return data.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - one unreadable file is skipped, not fatal
        return None


def collect(group: Group) -> list[dict[str, Any]]:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{group.name}.jsonl"
    rows: list[dict[str, Any]] = []
    per_repo: Counter[str] = Counter()
    examined = 0
    with out.open("w", encoding="utf-8") as handle:
        for repo, sha, marker in commits(group):
            if len(rows) >= TARGET:
                break
            if per_repo[repo] >= PER_REPO:
                continue
            for path, raw_url in added_ml_files(repo, sha):
                if per_repo[repo] >= PER_REPO or not raw_url:
                    continue
                raw = fetch(raw_url)
                examined += 1
                if raw is None:
                    continue
                found = scan(code_of(raw, notebook=path.endswith(".ipynb")))
                if not found.qualifies:
                    continue
                per_repo[repo] += 1
                row = {
                    "group": group.name, "repo": repo, "sha": sha, "path": path, "marker": marker,
                    "leaks": sorted(found.leaks), "practices": sorted(found.practices),
                    "evidence": found.evidence,
                }  # fmt: skip
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
    print(f"group {group.name}: {len(rows)} qualifying files from {examined} added files read")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=sorted(GROUPS), action="append")
    args = parser.parse_args()
    for name in args.group or sorted(GROUPS):
        collect(GROUPS[name])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
