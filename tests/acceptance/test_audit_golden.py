"""The audit MVP's golden test (`02 transition MVP plan.md`, Week 0).

**Written red on purpose; green since Week 3**, when the intervention engine
and the verdict policy landed (ADR-018). It is the finish line, written first: it says
what "done" means for the core engine before any of the engine exists, so the
engine is built toward a fixed target and not the other way round.

The Week-3 exit, verbatim from the plan: *every planted bug is CONFIRMED, the
clean fixture is TRUSTWORTHY, and corrected scores are within 0.02 of the true
values.*

The ground truth comes from `tests/audit_fixtures/truth.json`, which is
computed by running each fixture's bug-free twin, never typed in. The fixtures
themselves are checked by `tests/audit_fixtures/test_audit_fixtures.py`, which
is green: a test that "should fail" is only meaningful if the fixture it runs
against is known-good.

**The interface below is provisional.** `run_audit` and the shape of
`AuditResult` are this test's best guess at the smallest surface that can
express the plan's verdict vocabulary. Week 1-3 may rename things; what must
not move is what is *asserted*: verdict, per-finding status, measured drop
with its confidence interval, and the corrected score.

Run it with `uv run pytest -m audit_acceptance`. It is excluded from the unit
job and runs in its own CI job, now a hard gate.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.audit_acceptance

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "audit_fixtures"
TRUTH = json.loads((FIXTURE_DIR / "truth.json").read_text(encoding="utf-8"))
TOLERANCE: float = TRUTH["corrected_score_tolerance"]
ROWS: list[dict[str, Any]] = TRUTH["fixtures"]
BUGGY = [r for r in ROWS if r["bug"]]
CLEAN = [r for r in ROWS if not r["bug"]]

#: The plan's verdict rule: CONFIRMED needs a confidence interval that
#: excludes zero and a drop of at least this much.
MIN_CONFIRMED_DROP = 0.01

#: Looser than `TOLERANCE`, and measured rather than guessed. `fit_before_split` has 300 rows and
#: 300 features; its 5-fold CV mean varies by sd 0.025 per seed (30 seeds: min 0.553, max 0.658,
#: mean 0.614), and its recorded "true" 0.5871 is one low draw from that spread. A script that
#: averages 5 seeds therefore cannot be expected to match one seed's truth to 0.02.
REFERENCE_TOLERANCE = 0.035


#: What each fixture's author knows about their own data and the audit cannot measure: which
#: columns are recorded after the outcome (ADR-018's NEEDS_HUMAN amendment). Taken from the
#: fixture's own description, not from truth.json's answer key.
KNOWN_POST_OUTCOME: dict[str, list[str]] = {"post_outcome_column": ["retention_offer_minutes"]}


def _user_who_knows(name: str) -> Any:
    def ask(question: dict[str, Any]) -> list[str] | None:
        if question.get("question") == "post_outcome_columns":
            return KNOWN_POST_OUTCOME.get(name)
        return None  # accept the inferred entity key

    return ask


@functools.cache
def _audit(name: str) -> Any:
    # Cached: one audit per fixture, asserted on from several tests, because an audit is
    # a real traced run plus repeated cross-validation (about a minute each).
    # Imported inside the function so that, until week 3, the failure is a
    # clear "ModuleNotFoundError: app.audit.api" per fixture instead of one
    # collection error that hides which fixtures would otherwise pass.
    from app.audit.api import run_audit

    return run_audit(
        FIXTURE_DIR / "notebooks" / f"{name}.ipynb",
        use_llm=False,
        interactive=True,
        ask=_user_who_knows(name),
    )


def test_unanswered_a_dropped_column_is_an_open_question_not_a_verdict() -> None:
    """Without the user's answer, the measured drop alone must not confirm the column: a
    strong legitimate feature would drop the score just as much (the Kaggle obesity case)."""
    from app.audit.api import run_audit

    result = run_audit(FIXTURE_DIR / "notebooks" / "post_outcome_column.ipynb", use_llm=False)

    assert _text(result.verdict) == "UNVERIFIABLE"
    [drop] = [f for f in result.findings if _text(f.intervention) == "DROP_COLUMN"]
    assert _text(drop.status) == "SUSPECTED"
    assert drop.detail["needs_confirmation"] == ["retention_offer_minutes"]
    assert drop.measured_drop >= MIN_CONFIRMED_DROP, "the measurement itself is unchanged"


def _text(value: Any) -> str:
    """Enums and plain strings compare the same way."""
    return str(getattr(value, "value", value))


@pytest.mark.parametrize("row", BUGGY, ids=lambda r: r["name"])
def test_every_planted_bug_is_confirmed_with_a_measured_drop(row: dict[str, Any]) -> None:
    result = _audit(row["name"])

    assert _text(result.verdict) == "INFLATED"

    matching = [
        f
        for f in result.findings
        if _text(f.intervention) == row["expected_intervention"] and _text(f.status) == "CONFIRMED"
    ]
    assert matching, (
        f"{row['name']}: no CONFIRMED finding for {row['expected_intervention']}; "
        f"got {[(_text(f.intervention), _text(f.status)) for f in result.findings]}"
    )
    finding = matching[0]
    assert finding.measured_drop >= MIN_CONFIRMED_DROP
    assert finding.ci_low > 0, "the confidence interval must exclude zero"
    assert finding.ci_low <= finding.measured_drop <= finding.ci_high


@pytest.mark.parametrize("row", BUGGY, ids=lambda r: r["name"])
def test_the_corrected_score_lands_within_tolerance_of_the_truth(row: dict[str, Any]) -> None:
    result = _audit(row["name"])

    assert result.corrected_score == pytest.approx(row["true_score"], abs=TOLERANCE)


@pytest.mark.parametrize("row", CLEAN, ids=lambda r: r["name"])
def test_the_clean_notebook_is_trustworthy_with_no_confirmed_finding(
    row: dict[str, Any],
) -> None:
    result = _audit(row["name"])

    assert _text(result.verdict) == "TRUSTWORTHY"
    assert [f for f in result.findings if _text(f.status) == "CONFIRMED"] == []
    assert result.corrected_score == pytest.approx(row["true_score"], abs=TOLERANCE)


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["name"])
def test_the_claimed_score_is_identified_from_the_notebook(row: dict[str, Any]) -> None:
    """Week 1's exit: the claimed score is found automatically in at least 5 of
    the 6 fixtures. Asserted here for all six, because the fixtures print it
    in one canonical way and a miss is a bug worth seeing."""
    result = _audit(row["name"])

    assert result.claimed_score == pytest.approx(row["claimed_score"], abs=0.005)


@pytest.mark.parametrize("row", BUGGY, ids=lambda r: r["name"])
def test_the_generated_reference_pipeline_runs_and_lands_near_the_true_score(
    row: dict[str, Any],
) -> None:
    """End to end: the script edml writes, with the user's data pasted into its placeholder,
    must reproduce the bug-free score. The data comes from the fixture's own setup cells,
    which is the one thing the generator cannot recover from a notebook."""
    import sys

    sys.path.insert(0, str(FIXTURE_DIR))
    from audit_fixture_defs import FIXTURES
    from build_audit_fixtures import run_cells

    from app.audit.report.reference import generate_reference_pipeline

    fixture = next(f for f in FIXTURES if f.name == row["name"])
    script = generate_reference_pipeline(_audit(row["name"]), row["name"])
    assert script is not None

    data, _ = run_cells(list(fixture.setup_cells))
    frame, target = data["df"][data["features"]], data["df"][_target_of(data)]
    patched = script.replace("X: pd.DataFrame = ...", "X = _X").replace(
        "y: pd.Series = ...", "y = _y"
    )
    namespace: dict[str, Any] = {"_X": frame, "_y": target}
    exec(compile(patched, "<edml_fixed_pipeline>", "exec"), namespace)  # noqa: S102

    assert float(namespace["scores"].mean()) == pytest.approx(
        row["true_score"], abs=REFERENCE_TOLERANCE
    )


def _target_of(namespace: dict[str, Any]) -> str:
    return next(c for c in ("churned", "converted", "fraud") if c in namespace["df"].columns)
