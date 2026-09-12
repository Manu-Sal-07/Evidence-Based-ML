"""The LLM port.

ADR-010: a provider-agnostic interface in `domain/`, with adapters in
`infrastructure/`. The reasoning is short — "a provider SDK imported directly
into agent code welds the most volatile dependency in the system to its core"
— and the port costs about fifty lines.

Two things this interface deliberately does **not** do, both of which are the
point:

**It does not parse.** The port returns raw text and usage. Turning text into
a validated object is the caller's job, done against a Pydantic schema, so
there is exactly one place where "the model said something" becomes "the
system believes something". A port that returned parsed objects would spread
that boundary across every adapter.

**It does not retry.** Retry, reprompt-once-on-invalid-output, and the budget
check are policy, and policy that lives in an adapter gets implemented three
slightly different ways. `agents/planner.py` owns it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class LLMError(Exception):
    """Base for provider failures. Adapters translate; callers never see an SDK type."""


class LLMUnavailableError(LLMError):
    """The provider could not be reached, or returned 5xx/429 after retries.

    Distinct from a bad response on purpose: ADR-010's degraded mode parks the
    investigation in `NEEDS_LLM` when the provider is down, while a model that
    answers with nonsense is a different failure needing a different response.
    """


class LLMBudgetExceededError(LLMError):
    """The per-investigation token budget would be exceeded by this call.

    Raised *before* spending, so the budget is a limit rather than a report.
    """


@dataclass(frozen=True)
class LLMUsage:
    """What one call cost.

    Recorded per node in `agent_runs` so cost is attributable to a step rather
    than to a month. Token counts come from the provider; they are a fact
    about the call, not an estimate we compute.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: LLMUsage = field(default_factory=LLMUsage)


@dataclass(frozen=True)
class LLMRequest:
    """One call's inputs.

    `system` and `user` are separate fields rather than one concatenated
    string, because CLAUDE.md §6 requires dataset content to be passed as
    delimited, labelled **data** and never concatenated into instructions.
    Keeping the two apart in the type makes the rule structural: there is no
    single field an unwary caller could interpolate a column name into
    alongside the instructions.
    """

    system: str
    user: str
    # Tier, not a provider model name. ADR-010's model tiering: a cheap model
    # for classification-shaped nodes, a stronger one for planning and Skeptic
    # narration. The adapter maps a tier to whatever it actually calls, so
    # changing providers does not touch any agent.
    tier: str = "standard"
    max_output_tokens: int = 2048
    # Zero by default. Plan generation is not a creative task, and a
    # reproducible proposal is worth more than a varied one — the same
    # argument that ruled out a stochastic MI estimator in week 5.
    temperature: float = 0.0


class LLMPort(Protocol):
    """What every adapter must provide.

    One method. Anything more would be a provider feature leaking into the
    interface, which is what the port exists to prevent.
    """

    def complete(self, request: LLMRequest) -> LLMResponse: ...
