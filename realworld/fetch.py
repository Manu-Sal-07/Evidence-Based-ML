"""Download the manifest's notebooks into their own directories, verifying the pinned hash.

    uv run python -m realworld.fetch            # fetch everything not already present
    uv run python -m realworld.fetch --pin      # record the hash of newly fetched files

Downloaded notebooks are untrusted input twice over: they are third-party code, and they are
bytes from the network. So nothing here executes, imports or unpickles them -- it writes them to
disk and hashes them. Execution happens only in `audit.py`, only through the Docker runners
(ADR-015, ADR-016).

Each notebook lands in `cases/<id>/`, alone. An interpreter resolves imports from the directory
of the script it runs, so a notebook sharing a folder with another notebook's `utils.py` could
import it; one directory per case removes the question.

`--pin` is a separate, deliberate step. Fetch shows you a hash; you look at the notebook, then
pin it. A tool that fetched and trusted in one move would audit bytes nobody had read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request

from realworld.manifest import CASES, MANIFEST, UNPINNED, NotebookCase, load

#: A notebook is text. Anything much larger than this is not one, and we stop reading.
MAX_BYTES = 8 * 1024 * 1024
TIMEOUT_SECONDS = 60
#: A generic client name: the user's identity is not the notebook host's business.
USER_AGENT = "edml-benchmark/1.0 (+https://github.com/edml)"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    """Fetch at most MAX_BYTES. Only http(s): a manifest is reviewed, but not by a machine."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"refusing a non-http url: {url!r}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
        data: bytes = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError(f"{url} is larger than {MAX_BYTES} bytes")
    return data


def fetch_one(case: NotebookCase, *, force: bool = False) -> tuple[str, str]:
    """Returns (status, sha256). Never raises for a hash mismatch: it reports it."""
    destination = case.path
    if destination.exists() and not force:
        return "present", digest(destination.read_bytes())
    data = download(case.raw_url)
    got = digest(data)
    if case.sha256 != UNPINNED and got != case.sha256:
        # The bytes changed under a pinned hash. Do not write them: the point of pinning is
        # that an audited notebook cannot be swapped for a different one.
        return "MISMATCH", got
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return ("fetched" if case.sha256 != UNPINNED else "fetched-unpinned"), got


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin", action="store_true", help="write new hashes into the manifest")
    parser.add_argument("--force", action="store_true", help="re-download files already present")
    args = parser.parse_args()

    manifest = load()
    if not manifest.cases:
        print(f"{MANIFEST} has no cases yet")
        return 1

    # Only the self-contained ones. A `needs_data` or `needs_library` case can never be audited,
    # so downloading it would put a stranger's file on disk for no reason.
    candidates = [c for c in manifest.cases if c.data == "self_contained"]
    print(f"{len(candidates)} of {len(manifest.cases)} cases are self-contained")

    CASES.mkdir(parents=True, exist_ok=True)
    pinned: dict[str, str] = {}
    failures = 0
    for case in candidates:
        try:
            status, got = fetch_one(case, force=args.force)
        except (OSError, ValueError) as exc:
            print(f"{case.id:<28} ERROR {type(exc).__name__}: {exc}")
            failures += 1
            continue
        print(f"{case.id:<28} {status:<18} {got}")
        if status == "MISMATCH":
            failures += 1
        elif case.sha256 == UNPINNED:
            pinned[case.id] = got

    if args.pin and pinned:
        raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
        for entry in raw["cases"]:
            if entry["id"] in pinned:
                entry["sha256"] = pinned[entry["id"]]
        MANIFEST.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
        print(f"pinned {len(pinned)}: {', '.join(sorted(pinned))}")
    elif pinned:
        print(f"{len(pinned)} unpinned; review them, then re-run with --pin")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
