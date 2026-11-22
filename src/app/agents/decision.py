"""The `decide` node's LLM half: narration, with citations that must be real.

`domain/decision.py` already computed *what* to recommend and *how
confidently*, deterministically, from the verdict alone. This module's only
job is prose — `reasoning`, `tradeoffs`, `limitations`, `next_steps` — and the
one field among them that is not free text: `cited_evidence`.

**CONTEXT.md §16's guardrail, implemented.** "An LLM that cites evidence
which does not exist fails the write." The model is handed the exact set of
evidence ids that exist for this investigation and told to cite only from it;
`_parse_and_validate` checks every citation against that set before this
module ever returns success. A hallucinated id is not filtered out quietly —
it is exactly the class of failure `_parse_and_validate` returns an issue
for, and `narrate` reprompts once with the specific bad ids named, then
raises `DecisionRejectedError` rather than writing a decision that cites a
row that was never derived.

Same shape as `agents/planner.py`, on purpose: `Decision` implements
`DecisionNarratorPort` structurally, `application/decision.py` depends on the
port and never imports this module, and the same reprompt-once-then-fail
policy applies for the same reason — a model that answered badly twice is not
worth a third try at the caller's expense.
"""

from __future__ import annotations

import json
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.domain.decision import DecisionNarration, DecisionOutcome, DecisionRejectedError
from app.domain.entities import Verdict
from app.domain.llm import LLMPort, LLMRequest
from app.infrastructure.logging import get_logger

_log = get_logger("app.agents.decision")

_MAX_OUTPUT_TOKENS = 1024


class _NarrationPayload(BaseModel):
    """The JSON shape asked for. `extra='forbid'`, matching `PlanSpec`'s own
    rule: a field the model invented is a field nobody validated."""

    model_config = ConfigDict(extra="forbid")

    reasoning: str = Field(min_length=1, max_length=4000)
    tradeoffs: list[str] = Field(default_factory=list, max_length=16)
    limitations: list[str] = Field(default_factory=list, max_length=16)
    next_steps: list[str] = Field(default_factory=list, max_length=16)
    cited_evidence: list[UUID] = Field(default_factory=list, max_length=32)


class Decision:
    """Calls an LLM for narration; validates its citations before trusting them."""

    def __init__(self, llm: LLMPort) -> None:
        self._llm = llm

    def narrate(
        self,
        *,
        verdict: Verdict,
        recommendation: str,
        findings: list[dict[str, object]],
        evidence_summaries: list[dict[str, object]],
        valid_evidence_ids: frozenset[UUID],
    ) -> DecisionOutcome:
        system = _system_prompt()
        user = _user_prompt(
            verdict=verdict,
            recommendation=recommendation,
            findings=findings,
            evidence_summaries=evidence_summaries,
        )

        last_issue = ""
        for attempt in (1, 2):
            response = self._llm.complete(
                LLMRequest(
                    system=system, user=user, tier="standard", max_output_tokens=_MAX_OUTPUT_TOKENS
                )
            )
            narration, issue = _parse_and_validate(
                response.text, valid_evidence_ids=valid_evidence_ids
            )
            if narration is not None:
                _log.info("decision.accepted", attempts=attempt)
                return DecisionOutcome(narration=narration, attempts=attempt)

            last_issue = issue
            _log.warning("decision.rejected_attempt", attempt=attempt, issue=issue)
            if attempt == 1:
                # The second attempt gets the specific failure, not a louder
                # version of the same request — the same reprompt shape
                # `agents/planner.py` uses, for the same reason: the error is
                # the new information a retry needs.
                user = f"{user}\n\n{_correction_block(issue)}"

        raise DecisionRejectedError(
            f"the narrator did not produce a valid decision in two attempts: {last_issue}"
        )


def _parse_and_validate(
    text: str, *, valid_evidence_ids: frozenset[UUID]
) -> tuple[DecisionNarration | None, str]:
    """Text -> a narration, or the one reason it was refused.

    Returns the issue as a string rather than raising, mirroring
    `agents/planner.py::_parse_and_validate` — the caller's next move is to
    feed it back to the model, and an exception-driven reprompt path is a
    path for what is here an entirely expected outcome.
    """
    try:
        raw = json.loads(text)
    except (ValueError, TypeError) as exc:
        return None, f"response was not valid JSON: {exc}"

    try:
        payload = _NarrationPayload.model_validate(raw)
    except ValidationError as exc:
        return None, str(exc)

    invalid = sorted(str(i) for i in payload.cited_evidence if i not in valid_evidence_ids)
    if invalid:
        return None, f"cited evidence ids do not exist in this investigation: {invalid}"

    return (
        DecisionNarration(
            reasoning=payload.reasoning,
            tradeoffs=payload.tradeoffs,
            limitations=payload.limitations,
            next_steps=payload.next_steps,
            cited_evidence=payload.cited_evidence,
        ),
        "",
    )


def _correction_block(issue: str) -> str:
    return (
        "Your previous response was rejected for this reason:\n"
        f"{issue}\n\n"
        "Reply again with corrected JSON only, citing only evidence ids from the list given."
    )


def _system_prompt() -> str:
    return (
        "You explain an already-decided ML evaluation result. You output JSON only.\n"
        "\n"
        "Rules you must follow:\n"
        'Return a JSON object: {"reasoning": "...", "tradeoffs": [...], '
        '"limitations": [...], "next_steps": [...], "cited_evidence": [...]}.\n'
        "- reasoning: 1-3 sentences explaining the verdict and recommendation given below. "
        "You do not choose the recommendation; it is already decided.\n"
        "- tradeoffs, limitations, next_steps: short bullet-point strings.\n"
        "- cited_evidence: evidence ids (UUIDs) from the list provided that support your "
        "reasoning. Cite only ids from that list — an id that is not in it will be rejected.\n"
        "- Never invent a number, a metric value, or an evidence id."
    )


def _user_prompt(
    *,
    verdict: Verdict,
    recommendation: str,
    findings: list[dict[str, object]],
    evidence_summaries: list[dict[str, object]],
) -> str:
    # Findings and evidence summaries are wrapped as delimited, labelled DATA
    # (CLAUDE.md §6) — they may contain dataset-derived text (a column name,
    # a detector's message), and are never concatenated into the instruction
    # text above.
    return (
        f"Verdict: {verdict}\n"
        f"Recommendation (already decided, do not change it): {recommendation}\n"
        "\n"
        "<findings>\n"
        f"{json.dumps(findings, default=str)}\n"
        "</findings>\n"
        "\n"
        "<evidence>\n"
        f"{json.dumps(evidence_summaries, default=str)}\n"
        "</evidence>\n"
    )
