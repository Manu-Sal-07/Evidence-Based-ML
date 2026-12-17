"""The trace-image fallback (ADR-027): which image runs a notebook, decided only by whether it ran.

Fake runners stand in for containers; the Docker path itself is covered by
tests/integration/test_docker_environments.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.audit.environments import DockerEnvironments
from app.audit.trace.model import PipelineTrace

IMAGES = ("current", "legacy")
NOTEBOOK = Path("nb.ipynb")


class FakeTracer:
    def __init__(self, ok: bool, *, error: str | None = None, timed_out: bool = False) -> None:
        self.ok, self.error, self.timed_out = ok, error, timed_out
        self.calls: list[int] = []

    def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace:
        self.calls.append(seed_offset)
        return PipelineTrace(
            runner="docker",
            ok=self.ok,
            timed_out=self.timed_out,
            error=self.error,
            duration_seconds=0.0,
            events=[],
        )


class FakeAnalyst:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log = name, log

    def replay(self, *args: Any, **kwargs: Any) -> Any:
        self.log.append(self.name)

    def intervene(self, *args: Any) -> Any:
        self.log.append(self.name)

    def describe(self, *args: Any) -> Any:
        self.log.append(self.name)


def _environments(
    current: FakeTracer, legacy: FakeTracer, *, legacy_built: bool = True
) -> tuple[DockerEnvironments, list[str], list[str]]:
    analysed: list[str] = []
    probed: list[str] = []

    def available(image: str) -> bool:
        probed.append(image)
        return legacy_built

    env = DockerEnvironments(
        IMAGES,
        available=available,
        tracers=[current, legacy],  # type: ignore[list-item]
        analysts=[FakeAnalyst("current", analysed), FakeAnalyst("legacy", analysed)],  # type: ignore[list-item]
    )
    return env, analysed, probed


def _analyse_all(env: DockerEnvironments) -> None:
    env.replay(Path("."), None)  # type: ignore[arg-type]
    env.intervene(Path("."), None)  # type: ignore[arg-type]
    env.describe(Path("."), None)  # type: ignore[arg-type]


def test_a_notebook_that_runs_never_touches_the_older_image() -> None:
    current, legacy = FakeTracer(ok=True), FakeTracer(ok=True)
    env, analysed, probed = _environments(current, legacy)

    trace = env.run(NOTEBOOK)
    _analyse_all(env)

    assert trace.environment_note is None
    assert legacy.calls == [] and probed == []
    assert analysed == ["current"] * 3
    assert env.image == "current"


def test_a_notebook_that_fails_runs_and_is_analysed_in_the_older_image() -> None:
    current = FakeTracer(ok=False, error="ImportError: cannot import name 'plot_confusion_matrix'")
    legacy = FakeTracer(ok=True)
    env, analysed, _ = _environments(current, legacy)

    trace = env.run(NOTEBOOK)
    _analyse_all(env)
    env.run(NOTEBOOK, seed_offset=1)  # a later trace of the same notebook

    assert trace.ok
    assert trace.environment_note is not None
    assert "legacy" in trace.environment_note and "plot_confusion_matrix" in trace.environment_note
    # The analysis unpickles what the trace wrote, so it must use the image that wrote it.
    assert analysed == ["legacy"] * 3
    # And the choice sticks: a second trace does not go back to the image that failed.
    assert current.calls == [0] and legacy.calls == [0, 1]


def test_a_timeout_is_not_retried_in_another_image() -> None:
    current, legacy = FakeTracer(ok=False, timed_out=True, error="timed out"), FakeTracer(ok=True)
    env, analysed, _ = _environments(current, legacy)

    trace = env.run(NOTEBOOK)
    _analyse_all(env)

    assert not trace.ok and trace.environment_note is None
    assert legacy.calls == []
    assert analysed == ["current"] * 3


def test_an_unbuilt_older_image_is_skipped_and_the_first_failure_reported() -> None:
    current, legacy = FakeTracer(ok=False, error="TypeError: x"), FakeTracer(ok=True)
    env, _, probed = _environments(current, legacy, legacy_built=False)

    trace = env.run(NOTEBOOK)

    assert probed == ["legacy"]
    assert legacy.calls == []
    assert trace.error == "TypeError: x" and trace.environment_note is None


def test_when_no_image_completes_the_first_failure_is_the_one_reported() -> None:
    current = FakeTracer(ok=False, error="TypeError: in current")
    legacy = FakeTracer(ok=False, error="AttributeError: in legacy")
    env, analysed, _ = _environments(current, legacy)

    trace = env.run(NOTEBOOK)
    _analyse_all(env)

    assert trace.error == "TypeError: in current"
    assert (
        trace.environment_note is not None and "AttributeError: in legacy" in trace.environment_note
    )
    assert analysed == ["current"] * 3


def test_at_least_one_image_is_required() -> None:
    with pytest.raises(ValueError, match="at least one"):
        DockerEnvironments(())
