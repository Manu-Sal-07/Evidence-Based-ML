"""`_route_after_skeptic`, tested as the pure function it is.

The revision loop's bound — `hld.md` §4.3's "revisions < 2" — is checked in
exactly one place: this function. It needs no database, no LLM and no
checkpointer to get wrong, so it gets a unit suite that needs none of those
either, the same way `test_graph_state.py` tests the state object without a
running graph.
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from langgraph.graph import END

from app.agents.graph import _route_after_skeptic
from app.agents.nodes import MAX_REVISIONS
from app.agents.state import InvestigationState, NodeError


def _state(**overrides: object) -> InvestigationState:
    base: dict[str, object] = {
        "investigation_id": uuid4(),
        "dataset_version_id": uuid4(),
        "project_id": uuid4(),
        "user_id": uuid4(),
        "user_request": "what drives churn?",
    }
    base.update(overrides)
    return InvestigationState(**base)  # type: ignore[arg-type]


def test_a_supported_verdict_goes_straight_to_decide() -> None:
    assert _route_after_skeptic(_state(skeptic_verdict="SUPPORTED", revision_count=0)) == "decide"


def test_a_weakly_supported_verdict_also_goes_to_decide() -> None:
    """Weak support is still support — it does not spend a revision."""
    assert (
        _route_after_skeptic(_state(skeptic_verdict="WEAKLY_SUPPORTED", revision_count=0))
        == "decide"
    )


@pytest.mark.parametrize("verdict", ["UNSUPPORTED", "CONTRADICTED"])
def test_an_unsupported_verdict_revises_when_budget_remains(verdict: str) -> None:
    assert _route_after_skeptic(_state(skeptic_verdict=verdict, revision_count=0)) == "revise_plan"
    assert (
        _route_after_skeptic(_state(skeptic_verdict=verdict, revision_count=MAX_REVISIONS - 1))
        == "revise_plan"
    )


@pytest.mark.parametrize("verdict", ["UNSUPPORTED", "CONTRADICTED"])
def test_an_unsupported_verdict_reports_rather_than_loops_once_the_budget_is_spent(
    verdict: str,
) -> None:
    """`hld.md`'s own diagram: `revise_plan --> decide : revision budget exhausted`.

    Not `END` — an investigation that tried twice and never found support is
    a real, reportable outcome, and `decide` is what reports it honestly.
    """
    assert _route_after_skeptic(_state(skeptic_verdict=verdict, revision_count=MAX_REVISIONS)) == (
        "decide"
    )


def test_a_node_failure_ends_the_run_regardless_of_verdict() -> None:
    """The same guard every other conditional edge in this graph applies:
    a recorded error routes to END, not forward with bad inputs."""
    state = _state(
        skeptic_verdict="SUPPORTED",
        errors=[NodeError(node="skeptic", code="X", message="boom")],
    )
    assert _route_after_skeptic(state) == END


def test_max_revisions_matches_the_database_constraint() -> None:
    """`investigations_revision_count_check` (`data-model.md` §3.3) is
    `revision_count <= 2`. If this constant ever drifts from that CHECK, the
    graph would either loop past what the database allows (a write that
    fails at the worst possible moment) or stop one revision short of what
    the schema permits — both are the kind of drift a comment cannot catch."""
    assert MAX_REVISIONS == 2
