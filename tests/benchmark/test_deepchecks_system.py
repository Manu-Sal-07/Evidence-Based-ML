"""The Deepchecks baseline's interpreter guard. No Deepchecks install needed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.systems import deepchecks_system as ds  # noqa: E402

NOTEBOOK = Path(__file__).resolve().parents[2] / "benchmark" / "notebooks" / "fit_bc_b.ipynb"


def test_an_unset_interpreter_is_misconfiguration(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EDML_DEEPCHECKS_PYTHON", raising=False)

    with pytest.raises(ds.HarnessMisconfigured, match="EDML_DEEPCHECKS_PYTHON"):
        ds._interpreter()


def test_a_path_that_does_not_exist_is_caught_before_any_case_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checked up front, not discovered as a WinError 2 once per notebook."""
    monkeypatch.setenv("EDML_DEEPCHECKS_PYTHON", ".venv-nope/Scripts/python.exe")

    with pytest.raises(ds.HarnessMisconfigured, match="does not name a file that exists"):
        ds._interpreter()


def test_a_relative_path_is_resolved_so_createprocess_accepts_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The original bug: Windows CreateProcess rejects a relative path with forward slashes,
    so every one of the 33 cases failed. Resolving it makes either spelling launchable."""
    nested = tmp_path / "venv" / "Scripts"
    nested.mkdir(parents=True)
    fake = nested / "python.exe"
    fake.write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EDML_DEEPCHECKS_PYTHON", "venv/Scripts/python.exe")

    resolved = Path(ds._interpreter())

    assert resolved.is_absolute() and resolved == fake.resolve()


def test_misconfiguration_stops_the_run_instead_of_being_recorded_as_a_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bad path is not a finding about Deepchecks. If `predict` swallowed it, the scorer
    would read 33 errored cases as 33 missed detections and the score file would look whole."""
    monkeypatch.delenv("EDML_DEEPCHECKS_PYTHON", raising=False)
    monkeypatch.setattr(ds, "_first_split", lambda notebook: (None, None))

    with pytest.raises(ds.HarnessMisconfigured):
        ds.predict(NOTEBOOK)


def test_a_genuine_per_case_failure_is_still_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard must not swallow the honest error path that `error_rate` counts."""
    monkeypatch.setenv("EDML_DEEPCHECKS_PYTHON", sys.executable)

    def boom(notebook: Path) -> tuple[object, object]:
        raise RuntimeError("the notebook did not run")

    monkeypatch.setattr(ds, "_first_split", boom)
    prediction = ds.predict(NOTEBOOK)

    assert prediction.error is not None and "the notebook did not run" in prediction.error
    assert prediction.detections == []
