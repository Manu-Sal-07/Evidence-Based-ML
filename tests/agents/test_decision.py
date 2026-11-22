"""Tests for `agents/decision.py`.

CLAUDE.md §8: "assert on structured state transitions and validated output."
The one thing worth a whole file of tests here is threat-model.md §166's
named case: an LLM that cites evidence which does not exist must fail the
write, not have the id filtered out quietly and not be trusted because the
rest of the response looked reasonable.
"""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

from app.agents.decision import Decision
from app.domain.decision import DecisionRejectedError
from app.domain.llm import LLMUnavailableError
from app.infrastructure.llm.stub import StubLLM

_VERDICT = "SUPPORTED"
_RECOMMENDATION = "Adopt logistic_regression."


def _narration(cited: list[str], **overrides: object) -> str:
    payload: dict[str, object] = {
        "reasoning": "The candidate beat the baseline with a significant margin.",
        "tradeoffs": ["Slightly higher inference cost."],
        "limitations": ["Not tested under distribution shift."],
        "next_steps": ["Monitor in production."],
        "cited_evidence": cited,
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_a_valid_narration_citing_real_evidence_is_accepted() -> None:
    real_id = uuid4()
    llm = StubLLM([_narration([str(real_id)])])

    outcome = Decision(llm).narrate(
        verdict=_VERDICT,
        recommendation=_RECOMMENDATION,
        findings=[],
        evidence_summaries=[],
        valid_evidence_ids=frozenset({real_id}),
    )

    assert outcome.narration.cited_evidence == [real_id]
    assert outcome.attempts == 1
    assert llm.call_count == 1


def test_a_hallucinated_evidence_id_is_rejected_not_filtered() -> None:
    """threat-model.md §166: `test_hallucinated_evidence_id_rejected`.

    The response is otherwise perfectly well-formed — the failure has to
    come from the citation check specifically, not from a JSON or schema
    error that happens to also be present.
    """
    real_id = uuid4()
    hallucinated_id = uuid4()
    # Rejected twice: reprompted once, and repeats the same mistake.
    llm = StubLLM([_narration([str(hallucinated_id)])] * 2)

    with pytest.raises(DecisionRejectedError, match=str(hallucinated_id)):
        Decision(llm).narrate(
            verdict=_VERDICT,
            recommendation=_RECOMMENDATION,
            findings=[],
            evidence_summaries=[],
            valid_evidence_ids=frozenset({real_id}),
        )
    assert llm.call_count == 2


def test_a_corrected_citation_on_the_second_attempt_succeeds() -> None:
    """Reprompt-once-then-fail: the retry is a real second chance, not theatre."""
    real_id = uuid4()
    hallucinated_id = uuid4()
    llm = StubLLM([_narration([str(hallucinated_id)]), _narration([str(real_id)])])

    outcome = Decision(llm).narrate(
        verdict=_VERDICT,
        recommendation=_RECOMMENDATION,
        findings=[],
        evidence_summaries=[],
        valid_evidence_ids=frozenset({real_id}),
    )

    assert outcome.narration.cited_evidence == [real_id]
    assert outcome.attempts == 2
    # The reprompt names the specific bad id, not a generic complaint.
    assert str(hallucinated_id) in llm.requests[1].user


def test_a_mix_of_valid_and_hallucinated_ids_is_still_rejected() -> None:
    """One bad citation among several good ones is still a bad citation."""
    real_id, other_real_id, bad_id = uuid4(), uuid4(), uuid4()
    llm = StubLLM([_narration([str(real_id), str(bad_id)])] * 2)

    with pytest.raises(DecisionRejectedError, match=str(bad_id)):
        Decision(llm).narrate(
            verdict=_VERDICT,
            recommendation=_RECOMMENDATION,
            findings=[],
            evidence_summaries=[],
            valid_evidence_ids=frozenset({real_id, other_real_id}),
        )


def test_malformed_json_is_rejected_not_repaired() -> None:
    """ADR-010: 'never repair malformed output with regex.'"""
    llm = StubLLM(["not json at all", "still not json"])

    with pytest.raises(DecisionRejectedError):
        Decision(llm).narrate(
            verdict=_VERDICT,
            recommendation=_RECOMMENDATION,
            findings=[],
            evidence_summaries=[],
            valid_evidence_ids=frozenset(),
        )
    assert llm.call_count == 2


def test_an_unexpected_field_is_rejected() -> None:
    """`extra='forbid'`: a field the model invented is a field nobody validated."""
    bad = json.dumps(
        {
            "reasoning": "fine",
            "cited_evidence": [],
            "confidence": "high",  # not part of the narration schema
        }
    )
    llm = StubLLM([bad, bad])

    with pytest.raises(DecisionRejectedError):
        Decision(llm).narrate(
            verdict=_VERDICT,
            recommendation=_RECOMMENDATION,
            findings=[],
            evidence_summaries=[],
            valid_evidence_ids=frozenset(),
        )


def test_a_provider_outage_propagates_rather_than_being_treated_as_a_bad_answer() -> None:
    """`LLMUnavailableError` is not caught here — the caller (`application/decision.py`)
    decides how to degrade; this module does not silently convert one failure
    mode into the other."""
    llm = StubLLM([LLMUnavailableError("down")])

    with pytest.raises(LLMUnavailableError):
        Decision(llm).narrate(
            verdict=_VERDICT,
            recommendation=_RECOMMENDATION,
            findings=[],
            evidence_summaries=[],
            valid_evidence_ids=frozenset(),
        )


def test_the_recommendation_is_never_asked_of_the_model() -> None:
    """The prompt states the recommendation as already decided; it is never a
    field the model fills in — `_NarrationPayload` has no such field."""
    llm = StubLLM([_narration([])])

    Decision(llm).narrate(
        verdict=_VERDICT,
        recommendation=_RECOMMENDATION,
        findings=[],
        evidence_summaries=[],
        valid_evidence_ids=frozenset(),
    )

    request = llm.requests[0]
    assert _RECOMMENDATION in request.user
    assert "do not change it" in request.user.lower() or "already decided" in request.user.lower()
