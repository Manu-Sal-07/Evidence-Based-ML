"""Discovery and stability logic for repeated runs. No network, no provider."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark import run, spread  # noqa: E402


def _write(folder: Path, case: str, *confirmed: str, error: str | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{case}.json").write_text(
        json.dumps(
            {
                "case": case,
                "system": "frontier",
                "detections": [{"intervention": i, "level": "CONFIRMED"} for i in confirmed],
                "estimated_true_score": None,
                "error": error,
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Both modules resolve `results/` from their own HERE, so both are redirected."""
    monkeypatch.setattr(spread, "HERE", tmp_path)
    monkeypatch.setattr(run, "HERE", tmp_path)
    folder = tmp_path / "results"
    folder.mkdir()
    return folder


def test_the_canonical_run_comes_first_then_repeats_in_order(results: Path) -> None:
    for label in ("frontier", "frontier-r3", "frontier-r2", "edml"):
        (results / label).mkdir(parents=True)

    assert spread.run_folders("frontier") == ["frontier", "frontier-r2", "frontier-r3"]


def test_a_missing_canonical_run_does_not_invent_one(results: Path) -> None:
    (results / "frontier-r2").mkdir(parents=True)

    assert spread.run_folders("frontier") == ["frontier-r2"]


def test_only_confirmed_flags_count_toward_stability(results: Path) -> None:
    folder = results / "frontier"
    _write(folder, "a", "DROP_COLUMN")
    (folder / "b.json").write_text(
        json.dumps(
            {
                "case": "b",
                "system": "frontier",
                "detections": [{"intervention": "TIME_SPLIT", "level": "SUSPECTED"}],
                "estimated_true_score": None,
                "error": None,
            }
        ),
        encoding="utf-8",
    )

    got = spread.confirmed_by_case("frontier")

    assert got["a"] == frozenset({"DROP_COLUMN"})
    assert got["b"] == frozenset()  # SUSPECTED is not an answer the gate counts


def test_an_errored_case_is_absent_rather_than_an_empty_answer(results: Path) -> None:
    """An error is not 'found nothing': counting it as such would make a throttled run look
    stable, which is the same mistake the scorer's `error_rate` exists to prevent."""
    _write(results / "frontier", "a", error="LLMUnavailableError: 429")

    assert spread.confirmed_by_case("frontier") == {}
