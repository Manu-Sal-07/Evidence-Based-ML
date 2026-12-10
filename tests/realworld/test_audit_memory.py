"""Real notebooks need a higher memory ceiling than the golden fixtures.

handson-ml3-03-classification trains several classifiers over 70000x784 floats and died
with "the kernel died" at the platform's 2048 MB default -- after reaching its claimed
score, so it was memory, not a notebook defect. `_runners()` raises the ceiling for the
real-notebook harness only; this does not touch `ml/training.py`'s production default or
relax any other limit (CPU, pids, network).
"""

from __future__ import annotations

from realworld import audit


def test_the_trace_runner_gets_a_higher_memory_ceiling() -> None:
    runners = audit._runners()
    limits = runners["trace_runner"]._limits

    assert limits.memory_mb == audit._REALWORLD_MEMORY_MB
    assert limits.memory_mb > 2048, "must exceed the platform default or the fix did nothing"


def test_the_trace_runner_gets_more_wall_clock_too() -> None:
    """handson-ml3-03-classification ran to 904.5s and was cut off by the 900s platform
    default, after memory was no longer the blocker."""
    runners = audit._runners()
    limits = runners["trace_runner"]._limits

    assert limits.total_timeout == audit._REALWORLD_TOTAL_TIMEOUT
    assert limits.total_timeout > 900
    assert limits.cell_timeout == audit._REALWORLD_CELL_TIMEOUT


def test_the_analysis_runner_gets_the_same_ceiling() -> None:
    runners = audit._runners()

    assert runners["analysis_runner"]._memory_mb == audit._REALWORLD_MEMORY_MB


def test_other_limits_are_untouched() -> None:
    """Only the memory budget changes; isolation itself does not relax."""
    from app.audit.trace.docker_runner import TraceLimits

    default = TraceLimits()
    limits = audit._runners()["trace_runner"]._limits

    assert limits.cpus == default.cpus
    assert limits.pids_limit == default.pids_limit
    assert limits.tmpfs_mb == default.tmpfs_mb
