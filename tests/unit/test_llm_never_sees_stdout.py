"""ADR-033: with a whole repository mounted, a notebook can print repository contents into its
stdout. That stdout must never reach an LLM. Pinned here, because it is true today only by
construction: the two LLM request builders take a Finding or column names, nothing else."""

from __future__ import annotations

import inspect

from app.audit.judge.verdict import Finding
from app.audit.llm import explain, post_outcome


def test_notebook_stdout_never_reaches_the_llm() -> None:
    assert list(inspect.signature(explain.build_request).parameters) == ["finding"]
    assert list(inspect.signature(post_outcome.build_request).parameters) == ["columns"]
    assert "stdout" not in Finding.model_fields
    assert not any("stdout" in name for name in Finding.model_fields)
