"""Propose manifest candidates from public repositories, without looking first.

    uv run python -m realworld.discover owner/repo [owner/repo ...]

The sample this produces is the gate's deciding evidence (ADR-021 clause 3), so the order of
operations is the method, not an implementation detail:

1. **Repositories are chosen before any notebook is read.** They go on the command line.
2. Every `.ipynb` in each repository is listed from the git tree.
3. A **mechanical** filter decides `self_contained` vs `needs_data` by looking for a data loader
   that needs nothing local. It is text inspection, never execution.
4. Everything that passes is audited. Nothing is dropped for looking clean, and nothing is kept
   for looking buggy.

Reversing 1 and 3 -- searching for notebooks that look flawed -- would make a measured inflation
rate meaningless, which is the one thing this sample exists to produce.

Unauthenticated GitHub API: 60 requests an hour, two per repository. The licence is read from
the API rather than guessed, and a repository with no licence is reported and skipped: no licence
means no permission to redistribute, and even a hash-pinned reference should name real terms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

from realworld.available import load as available_modules
from realworld.available import missing_from_image
from realworld.fetch import download
from realworld.manifest import MANIFEST

API = "https://api.github.com"
#: Licences permitting the audit and the write-up to quote findings. Anything else is reported.
PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc0-1.0", "unlicense", "isc"}

#: A data source that ships with an installed library and touches no network. `load_*` returns
#: a dataset bundled in the wheel and `make_*` generates one, so both are genuinely offline.
#:
#: `fetch_*` is NOT here, and the distinction is not pedantry: it was the bug. The first
#: version of this tuple matched `(load|fetch|make)_[a-z_]+\(`, so `fetch_california_housing`
#: and `fetch_lfw_people` were labelled self-contained while NEEDS_NETWORK named only
#: `fetch_openml`. Three notebooks were admitted on that label and then failed in the
#: container with `URLError: Temporary failure in name resolution` -- recorded as UNVERIFIABLE,
#: against the notebook, for a download our own classifier had promised was not there.
#: scikit-learn's naming convention says this outright: load bundled, fetch remote.
#:
#: `sns.load_dataset` is out for the same reason -- despite the name it downloads from GitHub.
SELF_CONTAINED = (
    re.compile(r"sklearn\.datasets|from\s+sklearn\s+import\s+datasets"),
    re.compile(r"\b(load|make)_[a-z_]+\s*\("),
    re.compile(r"statsmodels\.api\.datasets|sm\.datasets"),
)
#: Fetches data at run time. Not self-contained *here*: the trace container has no network.
#: `fetch_[a-z_]+` covers every scikit-learn remote loader by convention rather than by a list
#: that goes stale, and seaborn's misleadingly-named `load_dataset` is listed explicitly.
NEEDS_NETWORK = re.compile(
    r"read_(csv|excel|parquet|json)\s*\(\s*['\"]https?://|urlretrieve|requests\.get"
    r"|urlopen|\bfetch_[a-z_]+\s*\(|wget|curl\s+http"
    r"|seaborn\.load_dataset|sns\.load_dataset"
)
#: Libraries the trace image does not install. Skipped rather than run and recorded as an error:
#: a container missing TensorFlow says nothing about the notebook.
NEEDS_LIBRARY = re.compile(
    r"\bimport\s+(tensorflow|torch|keras|jax)\b|\bfrom\s+(tensorflow|torch|keras|jax)\b"
)
#: A local file. One of these and the notebook cannot run anywhere but its author's machine.
NEEDS_LOCAL = re.compile(r"read_(csv|excel|parquet|json)\s*\(\s*['\"](?!https?://)[^'\"]+['\"]")
#: A held-out evaluation. Without one there is no protocol to correct.
SPLITS = re.compile(
    r"train_test_split|KFold|StratifiedKFold|GroupKFold|TimeSeriesSplit|ShuffleSplit"
    r"|cross_val_score|cross_validate|GridSearchCV|RandomizedSearchCV"
)
#: A *supervised* metric, named explicitly. `_score(` alone matched `silhouette_score`, which is
#: how a clustering notebook with no claimed accuracy got through the first pass.
SUPERVISED_METRIC = re.compile(
    r"accuracy_score|balanced_accuracy_score|roc_auc_score|average_precision_score"
    r"|f1_score|precision_score|recall_score|log_loss|r2_score|mean_squared_error"
    r"|mean_absolute_error|classification_report|\.score\s*\("
)


def api_json(url: str) -> Any:
    return json.loads(download(url))


def slug(owner: str, repo: str, path: str) -> str:
    """Truncate the repository name, never the file's -- `ch13_part1/2/3` share a prefix and
    differ only at the end, so trimming the tail collides three notebooks into one id."""
    stem = re.sub(r"[^a-z0-9]+", "-", Path(path).stem.lower()).strip("-")
    short = re.sub(r"[^a-z0-9]+", "-", repo.lower()).strip("-")[:18]
    cleaned = f"{short}-{stem[-28:]}".strip("-")
    return cleaned or f"{owner}-{repo}".lower()[:48]


def deduplicate(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ids must be unique: `manifest.NotebookCase.path` derives a directory from the id, so a
    collision would have two notebooks overwrite each other's file."""
    seen: dict[str, int] = {}
    for case in cases:
        base = case["id"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            case["id"] = f"{base[:45]}-{seen[base]}"
    return cases


def notebook_code(raw: str) -> str:
    """Just the code cells.

    Classifying the whole .ipynb JSON counted markdown prose and, worse, *stored cell outputs*:
    a printed accuracy in a saved output looked like evidence the notebook computes one. Two
    notebooks were admitted on a metric they never call.
    """
    try:
        cells = json.loads(raw).get("cells", [])
    except (json.JSONDecodeError, AttributeError):
        return ""
    if not isinstance(cells, list):
        return ""
    return "\n".join(
        "".join(cell.get("source") or [])
        for cell in cells
        if isinstance(cell, dict) and cell.get("cell_type") == "code"
    )


def classify(source: str) -> tuple[str, str]:
    """(data, reason), from the notebook's text alone.

    Both a split and a supervised metric are required, not either. Requiring only one let a
    clustering notebook through on `silhouette_score` and a plotting notebook through on a bare
    `.score(`; neither states a claimed accuracy that a corrected protocol could move.
    """
    if not SPLITS.search(source):
        return "needs_data", "no train/test split or cross-validation: no protocol to correct"
    if not SUPERVISED_METRIC.search(source):
        return "needs_data", "no supervised metric: no claimed score to inflate"
    # Ask the image what it can import, rather than keeping a list of frameworks by hand. This
    # catches a repo-local helper (`python_environment_check`) and an unpinned third-party import
    # (`mglearn`) as well as TensorFlow, and it cannot drift from the image the way a list does.
    absent = sorted(missing_from_image(source))
    if absent:
        return "needs_library", f"imports {', '.join(absent[:3])}, absent from the trace image"
    if not available_modules():
        # No listing committed yet, so fall back to the hand-written floor rather than admitting
        # everything: an unjudgeable notebook is better skipped than recorded as a failure.
        library = NEEDS_LIBRARY.search(source)
        if library:
            return "needs_library", f"imports {library.group(0).split()[-1]}"
    network = NEEDS_NETWORK.search(source)
    if network:
        return "needs_network", f"fetches data at run time ({network.group(0)[:30]})"
    local = NEEDS_LOCAL.search(source)
    contained = sum(bool(p.search(source)) for p in SELF_CONTAINED)
    if local and contained < 2:
        return "needs_data", f"reads a local file ({local.group(0)[:40]})"
    if contained < 2:
        return "needs_data", "no library or URL data source found"
    return "self_contained", "loads its data from a library or a URL"


def repo_candidates(spec: str) -> tuple[list[dict[str, Any]], list[str]]:
    owner, _, repo = spec.partition("/")
    if not owner or not repo:
        return [], [f"{spec}: expected owner/repo"]
    meta = api_json(f"{API}/repos/{owner}/{repo}")
    licence = ((meta.get("license") or {}).get("spdx_id") or "NONE").strip()
    if licence.lower() not in PERMISSIVE:
        return [], [f"{spec}: licence {licence!r} is not on the permissive list; skipped"]

    branch = meta["default_branch"]
    tree = api_json(f"{API}/repos/{owner}/{repo}/git/trees/{branch}?recursive=1")
    if tree.get("truncated"):
        return [], [f"{spec}: git tree truncated; narrow the repository and retry"]
    paths = [e["path"] for e in tree["tree"] if e["path"].endswith(".ipynb")]

    out: list[dict[str, Any]] = []
    notes: list[str] = []
    seen_bytes: dict[str, str] = {}
    seen_names: dict[str, str] = {}
    for path in sorted(paths):
        # Percent-encode each path segment: a literal space or '#' in the path
        # (e.g. "Facts/Blame Plotting.ipynb") otherwise breaks the raw URL, and the
        # notebook is silently dropped under a misleading "could not fetch" note.
        encoded_path = "/".join(urllib.parse.quote(part) for part in path.split("/"))
        raw = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{encoded_path}"
        try:
            body = download(raw)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            notes.append(f"{spec}/{path}: could not fetch ({type(exc).__name__})")
            continue
        fingerprint = hashlib.sha256(body).hexdigest()
        if fingerprint in seen_bytes:
            notes.append(f"{spec}/{path}: byte-identical to {seen_bytes[fingerprint]}; skipped")
            continue
        seen_bytes[fingerprint] = path
        # The unit of the sample is a notebook, not a file. A repository keeping `notebooks/` and
        # `notebooks_v1/` holds two *editions* of one chapter -- different bytes, so the hash
        # above cannot catch them -- and counting both would double that chapter's weight.
        name = Path(path).name.lower()
        if name in seen_names:
            notes.append(f"{spec}/{path}: same notebook as {seen_names[name]}; skipped")
            continue
        seen_names[name] = path
        source = notebook_code(body.decode("utf-8", errors="replace"))
        if not source.strip():
            notes.append(f"{spec}/{path}: no code cells or unreadable JSON; skipped")
            continue
        data, reason = classify(source)
        out.append(
            {
                "id": slug(owner, repo, path),
                "page_url": f"https://github.com/{owner}/{repo}/blob/{branch}/{path}",
                "raw_url": raw,
                "author": meta["owner"]["login"],
                "licence": licence,
                "data": data,
                "notes": f"{path} -- {reason}",
            }
        )
    return out, notes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("repos", nargs="+", help="owner/repo, chosen before reading any notebook")
    parser.add_argument("--write", action="store_true", help="merge into notebooks.json")
    args = parser.parse_args()

    found: list[dict[str, Any]] = []
    for spec in args.repos:
        try:
            cases, notes = repo_candidates(spec)
        except (urllib.error.URLError, OSError, ValueError, KeyError) as exc:
            print(f"{spec}: ERROR {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for note in notes:
            print(f"  note: {note}")
        found.extend(cases)
        kept = sum(1 for c in cases if c["data"] == "self_contained")
        print(f"{spec}: {len(cases)} notebooks, {kept} self-contained")

    found = deduplicate(found)
    for case in found:
        mark = "+" if case["data"] == "self_contained" else " "
        print(f" {mark} {case['id']:<44} {case['notes'][:72]}")

    if not args.write:
        print(f"\n{len(found)} candidates; re-run with --write to merge into {MANIFEST.name}")
        return 0

    existing = (
        json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {"cases": []}
    )
    seen = {c["id"] for c in existing["cases"]}
    added = [c for c in found if c["id"] not in seen]
    existing["cases"].extend(added)
    MANIFEST.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"\nadded {len(added)} to {MANIFEST.name} (all unpinned; fetch, read, then --pin)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
