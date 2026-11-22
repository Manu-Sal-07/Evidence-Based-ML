"""The decision port, and the deterministic half of the Decision engine.

`hld.md` §4.3 labels `decide` "deterministic inputs, **LLM narration**" — the
same split `skeptic` gets, applied to a different output shape. This module
holds the half that is deterministic: `recommendation_for` and
`confidence_for` turn a `Verdict` into what gets recommended and how
confidently, and neither function ever sees an LLM response. The model is
handed the result and asked only to explain it.

**Why the recommendation itself is not the LLM's to choose.** The prime
directive: "Deterministic code calculates, validates and decides... An LLM
never enforces anything. Not permissions, not authorization, not limits, not
verdicts." A recommendation is exactly the kind of thing "decides" refers to
— which model ships is not a matter of taste the way a paragraph of prose is,
and an LLM that could override it would be an LLM enforcing a decision this
system exists to keep out of its hands.

The port itself follows `domain/planning.py`'s shape precisely: a `Protocol`
here, a concrete LLM-calling implementation in `agents/decision.py`, so
`application/decision.py` depends on neither an LLM SDK nor `agents/` at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

from app.domain.entities import Confidence, Verdict

#: `SUPPORTED` and `WEAKLY_SUPPORTED` both recommend the candidate — the
#: difference between them is confidence, not direction. `UNSUPPORTED` and
#: `CONTRADICTED` both recommend keeping the baseline, for the same reason:
#: an inconclusive result and a confidently negative one lead to the same
#: action, "do not ship this candidate", even though they are different
#: facts about why.
_RECOMMENDS_CANDIDATE: frozenset[Verdict] = frozenset({"SUPPORTED", "WEAKLY_SUPPORTED"})

_CONFIDENCE_FOR_VERDICT: dict[Verdict, Confidence] = {
    "SUPPORTED": "high",
    "WEAKLY_SUPPORTED": "medium",
    "UNSUPPORTED": "low",
    "CONTRADICTED": "low",
}


def recommendation_for(verdict: Verdict, model_key: str) -> str:
    """What to do, in one deterministic sentence.

    Read alongside `confidence_for`: this says *what*, that says *how sure*.
    Neither is prose the model wrote — both are templated from the verdict,
    which is what makes a decision reproducible from its own report without
    re-asking a model anything.
    """
    if verdict in _RECOMMENDS_CANDIDATE:
        return f"Adopt {model_key}."
    return "Keep the current baseline; the candidate was not supported by the evidence."


def confidence_for(verdict: Verdict) -> Confidence:
    return _CONFIDENCE_FOR_VERDICT[verdict]


@dataclass(frozen=True)
class DecisionNarration:
    """The LLM's contribution: prose, plus which evidence it leans on.

    `cited_evidence` is the one field here that is not free text, and it is
    the field CONTEXT.md §16's guardrail is about: "an LLM that cites
    evidence which does not exist fails the write." The port validates every
    id against the investigation's own evidence before this object is ever
    returned successfully — see `agents/decision.py` — so by the time one
    exists, every citation in it is real.
    """

    reasoning: str
    tradeoffs: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    cited_evidence: list[UUID] = field(default_factory=list)


@dataclass(frozen=True)
class DecisionOutcome:
    narration: DecisionNarration
    attempts: int = 1


class DecisionRejectedError(Exception):
    """No valid narration was produced within the attempt budget.

    Distinct from `LLMUnavailableError` for the same reason it is in
    `agents/planner.py`: this is "the model answered, and answered badly
    twice", not "the provider could not be reached." The two need different
    responses — one is worth retrying later, the other is not.
    """

    def __init__(self, message: str, invalid_evidence_ids: tuple[UUID, ...] = ()) -> None:
        super().__init__(message)
        self.invalid_evidence_ids = invalid_evidence_ids


class DecisionNarratorPort(Protocol):
    def narrate(
        self,
        *,
        verdict: Verdict,
        recommendation: str,
        findings: list[dict[str, object]],
        evidence_summaries: list[dict[str, object]],
        valid_evidence_ids: frozenset[UUID],
    ) -> DecisionOutcome: ...
