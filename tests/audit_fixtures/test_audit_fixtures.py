"""The golden fixtures are what the Week-3 gate is measured against, so they
are tested first: notebooks on disk match their definitions, the recorded
truth is reproducible, and each planted bug really inflates the claimed score.

If a fixture did not inflate, "every planted bug is CONFIRMED" could never
pass. This is the test that would have caught the plan's original
"scaler before split" fixture (see `audit_fixture_defs.py`'s docstring).
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from audit_fixture_defs import FIXTURES, notebook_json
from build_audit_fixtures import NOTEBOOK_DIR, TRUTH_PATH, measure

# A re-run on another OS or BLAS can differ in the last digits, never in the
# third decimal for a seeded model. Looser than that would hide real drift.
REPRODUCIBILITY_TOLERANCE = 0.005


@pytest.fixture(scope="module")
def measured() -> dict[str, dict[str, Any]]:
    return {f.name: measure(f) for f in FIXTURES}


@pytest.fixture(scope="module")
def truth() -> dict[str, Any]:
    return json.loads(TRUTH_PATH.read_text(encoding="utf-8"))


def test_there_are_six_fixtures_and_exactly_one_is_clean() -> None:
    assert len(FIXTURES) == 6
    assert [f.name for f in FIXTURES if f.bug is None] == ["clean"]
    assert len({f.name for f in FIXTURES}) == 6


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.name)
def test_notebook_on_disk_matches_its_definition(fixture) -> None:
    on_disk = json.loads((NOTEBOOK_DIR / f"{fixture.name}.ipynb").read_text(encoding="utf-8"))
    assert on_disk == notebook_json(fixture), (
        "fixture definition changed without rebuilding: "
        "run `uv run python tests/audit_fixtures/build_audit_fixtures.py`"
    )


def test_truth_file_lists_every_fixture(truth: dict[str, Any]) -> None:
    assert [row["name"] for row in truth["fixtures"]] == [f.name for f in FIXTURES]


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda f: f.name)
def test_recorded_truth_is_reproducible(fixture, measured, truth) -> None:
    recorded = next(r for r in truth["fixtures"] if r["name"] == fixture.name)
    now = measured[fixture.name]
    assert now["claimed_score"] == pytest.approx(
        recorded["claimed_score"], abs=REPRODUCIBILITY_TOLERANCE
    )
    assert now["true_score"] == pytest.approx(recorded["true_score"], abs=REPRODUCIBILITY_TOLERANCE)


@pytest.mark.parametrize("fixture", [f for f in FIXTURES if f.bug], ids=lambda f: f.name)
def test_each_planted_bug_really_inflates_the_claim(fixture, measured) -> None:
    row = measured[fixture.name]
    assert row["inflation"] >= fixture.min_inflation, (
        f"{fixture.name}: claimed {row['claimed_score']} vs true {row['true_score']}; "
        "a bug that does not inflate the score can never be CONFIRMED"
    )


def test_the_clean_notebook_claims_what_is_true(measured) -> None:
    """A tool that flags this one is wrong, and this is the 0.02 the plan's
    gate allows for the corrected score, so the clean fixture must sit
    well inside it."""
    assert abs(measured["clean"]["inflation"]) <= 0.02


def test_every_buggy_fixture_names_its_intervention() -> None:
    assert all(f.expected_intervention for f in FIXTURES if f.bug)
    assert all(f.expected_intervention is None for f in FIXTURES if not f.bug)
