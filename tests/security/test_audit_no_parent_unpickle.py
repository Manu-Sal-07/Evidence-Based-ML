"""ADR-015, Rule 1: the audit's parent process never unpickles a capture.

A pickle written by hostile code runs that code when loaded. Every path the
parent takes (running a notebook, running a script, reading the capture index)
is executed here with `pickle.load`, `pickle.loads` and `pickle.Unpickler`
replaced by tripwires. If any parent-side code ever starts reading
`capture.pkl`, this fails.

The kernel and script subprocesses are separate processes and are not
affected by the patch, which is the point: only they, and the sandbox, may
touch pickles.
"""

from __future__ import annotations

import pickle
import textwrap
from pathlib import Path

import pytest

from app.audit.trace.runner import LocalTraceRunner

pytestmark = pytest.mark.security

SCRIPT = textwrap.dedent(
    """
    from sklearn.linear_model import LogisticRegression
    import numpy as np
    LogisticRegression().fit(np.random.RandomState(0).rand(40, 2), [0, 1] * 20)
    print("ROC AUC: 0.5")
    """
)


@pytest.fixture
def tripwire(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def trip(name: str):  # noqa: ANN202
        def _raise(*args: object, **kwargs: object) -> None:
            calls.append(name)
            raise AssertionError(f"the parent process called pickle.{name}")

        return _raise

    for name in ("load", "loads", "Unpickler"):
        monkeypatch.setattr(pickle, name, trip(name))
    return calls


def test_running_a_script_never_unpickles_in_the_parent(
    tripwire: list[str], tmp_path: Path
) -> None:
    script = tmp_path / "s.py"
    script.write_text(SCRIPT, encoding="utf-8")

    trace = LocalTraceRunner(total_timeout=120).run(script)

    try:
        assert trace.ok and trace.capture is not None
        assert (Path(trace.artifact_dir or "") / "capture.pkl").exists(), "no artifact to protect"
        assert tripwire == []
    finally:
        trace.discard_artifacts()


def test_running_a_notebook_never_unpickles_in_the_parent(
    tripwire: list[str], tmp_path: Path
) -> None:
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_code_cell(SCRIPT)]
    path = tmp_path / "n.ipynb"
    nbformat.write(nb, str(path))

    trace = LocalTraceRunner(total_timeout=120).run(path)

    try:
        assert trace.ok and trace.capture is not None
        assert tripwire == []
    finally:
        trace.discard_artifacts()


def test_the_tripwire_itself_works(tripwire: list[str]) -> None:
    """A tripwire that cannot fire proves nothing."""
    with pytest.raises(AssertionError, match="parent process called pickle.loads"):
        pickle.loads(b"")  # noqa: S301 - the tripwire raises before anything is read
    assert tripwire == ["loads"]
