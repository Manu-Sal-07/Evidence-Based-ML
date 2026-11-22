"""Unit tests for the graph's state object.

ADR-006's first consequence is that state must be fully serializable, and that
is not a style preference — it is what makes the pause possible. A field that
cannot survive a JSON round trip is a field that cannot survive the gap
between the worker exiting and another process resuming days later.

These tests are cheap and they guard the expensive failure: a `DataFrame`
smuggled into state would work perfectly in every in-process test and fail
only at a real resume, in production, on a checkpoint written a week earlier.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pandas as pd
import pytest
from pydantic import ValidationError

from app.agents.state import InvestigationState, NodeError


def _state(**overrides) -> InvestigationState:
    base = {
        "investigation_id": uuid4(),
        "dataset_version_id": uuid4(),
        "project_id": uuid4(),
        "user_id": uuid4(),
        "user_request": "what drives churn?",
    }
    base.update(overrides)
    return InvestigationState(**base)


def test_state_round_trips_through_json() -> None:
    """The property the whole pause depends on."""
    state = _state(
        problem_spec={"task_type": "binary_classification", "target": "churn"},
        critical_leakage_columns=["last_activity"],
        plan_version_ids=[uuid4(), uuid4()],
        skeptic_verdict="WEAKLY_SUPPORTED",
        revision_count=1,
    )

    revived = InvestigationState.model_validate(json.loads(state.model_dump_json()))

    assert revived == state


def test_a_dataframe_cannot_be_put_into_state() -> None:
    """The specific mistake ADR-006 warns about.

    A DataFrame in state works in every in-process test and fails only at a
    real cross-process resume — so it has to be impossible, not discouraged.
    """
    with pytest.raises(ValidationError):
        _state(problem_spec=pd.DataFrame({"a": [1, 2]}))  # type: ignore[arg-type]


def test_an_unknown_field_is_rejected() -> None:
    """`extra="forbid"`, so a node cannot quietly stash something.

    Without it, a node adding `state["session"] = session` would be accepted,
    serialized, and explode at resume time far from the line that caused it.
    """
    with pytest.raises(ValidationError):
        _state(open_session="not serializable")


def test_state_carries_ids_rather_than_documents() -> None:
    """A checkpoint is written on every super-step, so state size is
    multiplied by the number of steps. The profile is a large JSONB document
    that is already in Postgres, immutable, and one indexed lookup away."""
    state = _state()
    fields = set(InvestigationState.model_fields)

    assert "dataset_version_id" in fields
    assert "profile" not in fields
    assert "findings" not in fields
    assert "dataframe" not in fields
    # The largest field is a list of UUIDs.
    assert isinstance(state.plan_version_ids, list)


def test_errors_are_structured_not_strings() -> None:
    """A parked investigation has to be able to say why it parked."""
    state = _state()
    delta = state.with_error(
        NodeError(node="generate_plans", code="LLM_UNAVAILABLE", message="down", retryable=True)
    )

    assert delta["errors"][0].code == "LLM_UNAVAILABLE"
    assert delta["errors"][0].retryable is True


def test_with_error_does_not_mutate_the_state_it_was_called_on() -> None:
    """Nodes return deltas; LangGraph also holds the object they were given.

    Appending in place would mutate state the framework is concurrently
    merging into — a class of bug that shows up as a lost update under
    exactly the conditions that are hardest to reproduce.
    """
    state = _state()
    state.with_error(NodeError(node="n", code="C", message="m"))

    assert state.errors == []


def test_the_default_starting_node_is_the_graph_entry_point() -> None:
    assert _state().current_node == "understand_problem"


def test_revision_count_is_mirrored_from_the_database_not_owned_by_state() -> None:
    """`investigations.revision_count` carries a CHECK constraint.

    State caching it is fine; state being the authority would mean an agent
    loop bounded by a number in a serialized blob, which is bounded only
    until someone edits the blob.
    """
    assert _state(revision_count=2).revision_count == 2
    # No validator here caps it — the database does, deliberately.
    assert _state(revision_count=99).revision_count == 99
