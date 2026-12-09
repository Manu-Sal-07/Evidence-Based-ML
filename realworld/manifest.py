"""The notebooks to audit, as provenance records rather than copies.

A real notebook is someone else's work under someone else's licence, so this repository stores
a *reference* to each one -- URL, content hash, licence, author -- and never the file. `fetch.py`
downloads into `realworld/cases/`, which is gitignored, and refuses anything whose hash has
changed. That keeps a run reproducible (the hash pins the exact bytes audited), keeps the repo
free of redistributed work, and records what Week 6's author outreach needs: who wrote it, where
it lives, and what they published it under.

`data` describes how the notebook gets its inputs, because most public notebooks cannot run
anywhere but their author's machine:

* `self_contained` -- builds or loads its data from a library (scikit-learn, seaborn) or a URL
  the notebook itself fetches. These are the only ones that can be audited without judgement
  calls about substituting data, and the only ones Week 6 counts.
* `needs_data` -- expects a local CSV. Recorded so the sample is honest about what was skipped,
  never silently dropped.
* `needs_network` -- downloads its data at run time. The trace container runs `--network=none`
  (ADR-005, ADR-017), so these cannot run here *by design*. A notebook that fetches a URL is
  self-contained on a laptop and not self-contained in the sandbox; the sandbox is what matters.
* `needs_library` -- needs TensorFlow, Keras or PyTorch, which the trace image does not install.
  A separate category because the distinction matters for honesty: such a notebook would fail in
  the container, and *an error caused by our image is a fact about our harness, not about the
  notebook*. Counting it as an audit failure would overstate how often real notebooks defeat the
  tool, the same way a wrong interpreter path once made Deepchecks look blind.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).parent
MANIFEST = HERE / "notebooks.json"
CASES = HERE / "cases"

#: A hash that is not yet known. A case keeps this until it has been fetched once and pinned,
#: and `fetch.py` will not audit it: an unpinned notebook is bytes we have never looked at.
UNPINNED = "unpinned"


class NotebookCase(BaseModel):
    """One public notebook, identified by its bytes and not by its URL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,48}$")
    #: Where a human can read it, for the write-up and for contacting the author.
    page_url: str
    #: The raw bytes fetched. May differ from `page_url` (e.g. GitHub's raw host).
    raw_url: str
    author: str
    licence: str
    data: Literal["self_contained", "needs_data", "needs_library", "needs_network"]
    #: sha256 of the raw bytes, lowercase hex, or `UNPINNED`.
    sha256: str = Field(pattern=r"^(unpinned|[0-9a-f]{64})$", default=UNPINNED)
    #: Why this notebook is in the sample, and anything a reviewer should know.
    notes: str = ""

    @property
    def skip_reason(self) -> str:
        """The reason discovery recorded, taken out of `notes`.

        `notes` is written as "<path> -- <reason>" by `discover.py`. The path is useful to a
        reviewer and useless in a reason column, so only the part after the separator is a
        reason. Empty when there is no separator: a caller must then say so rather than
        present a file path as an explanation.
        """
        _, sep, reason = self.notes.partition(" -- ")
        return reason.strip() if sep else ""

    @property
    def path(self) -> Path:
        """Its own directory: downloaded files are untrusted and never share a folder."""
        return CASES / self.id / "notebook.ipynb"


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[NotebookCase]

    def auditable(self) -> list[NotebookCase]:
        """Pinned and self-contained. Everything else is reported as skipped, with its reason."""
        return [c for c in self.cases if c.sha256 != UNPINNED and c.data == "self_contained"]

    #: Fallback wording, by bucket. `data` is a coarse label and `notes` carries the actual
    #: finding, so these are only used when discovery recorded no reason.
    _FALLBACK_REASONS = {  # noqa: RUF012 - a constant map, not per-instance state
        "needs_data": "reads a local file, or has no held-out evaluation to correct",
        "needs_library": "needs a library the trace image does not install",
        "needs_network": "downloads its data; the trace container runs --network=none",
    }

    def skipped(self) -> list[tuple[NotebookCase, str]]:
        """Every excluded case with the reason **discovery actually recorded**.

        The reason is part of the result, so it has to be the true one. Returning the
        bucket's wording instead described 99 notebooks excluded for having no train/test
        split as "needs data that is not public", which is simply false -- `needs_data` is
        where `classify()` puts everything it will not audit, and the distinction lives in
        `notes`. A report that misstates why a case was dropped is worse than one that
        drops it silently, because it invites the wrong fix.
        """
        out: list[tuple[NotebookCase, str]] = []
        for case in self.cases:
            if case.data != "self_contained":
                out.append((case, case.skip_reason or self._FALLBACK_REASONS[case.data]))
            elif case.sha256 == UNPINNED:
                out.append((case, "not pinned: fetch it and record its hash"))
        return out


def load(path: Path | None = None) -> Manifest:
    target = path or MANIFEST
    if not target.exists():
        return Manifest(cases=[])
    return Manifest.model_validate_json(target.read_text(encoding="utf-8"))
