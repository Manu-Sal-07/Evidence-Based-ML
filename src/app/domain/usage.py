"""Tokens to money, at read time.

`01 roadmap.md` §5: "store tokens, not money." Tokens are a fact the provider
reports about a call. A price is a number on somebody's price sheet that
changes without notice, so it is applied here, when a response is built, and
never written down as if it had been observed.

Two rules decide what the numbers are allowed to claim:

- **A step that spent no tokens cost exactly zero.** That is a fact, not an
  assumption: every DETERMINISTIC node, and an LLM node that never reached
  its call.
- **A step that spent tokens on a model with no configured rate has an
  unknown cost — `None`, never zero.** Zero would be a claim that the call was
  free. That is true of a local Ollama model and false of every hosted
  provider, and this function cannot tell which is which without being told.
  The same rule propagates to the total: one unpriced step makes the total
  unknown, because a partial sum presented as a total understates the
  answer, and it does so quietly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from app.domain.entities import AgentRun

_PER_MILLION = Decimal(1_000_000)
# Six places: fractions of a cent are real at small-model prices, and a
# panel that rounded a 400-token call to $0.00 would be making the zero
# claim this module exists to avoid.
_QUANTUM = Decimal("0.000001")


@dataclass(frozen=True)
class TokenRate:
    """USD per million tokens, for one model."""

    prompt_per_million: Decimal
    completion_per_million: Decimal


@dataclass(frozen=True)
class UsageTotals:
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    # The sum of step durations. **Not** wall-clock time: an investigation
    # that sat at the approval pause for two days spent those days waiting
    # for a human, not computing, and folding them in would make the cost
    # panel's "time" measure something other than the system's own work.
    step_duration_ms: int
    estimated_cost_usd: Decimal | None
    # Every model that spent tokens without a configured rate — the reason
    # `estimated_cost_usd` is None, stated rather than left to be guessed.
    unpriced_models: tuple[str, ...]


def run_cost(run: AgentRun, rates: Mapping[str, TokenRate]) -> Decimal | None:
    """What one step cost, or None if it spent tokens nobody has priced."""
    if run.total_tokens == 0:
        # Quantized like every other result, so a client sees one format —
        # "0.000000" beside "0.000256", not "0" beside it.
        return Decimal(0).quantize(_QUANTUM)
    rate = rates.get(run.model) if run.model else None
    if rate is None:
        return None
    cost = (
        Decimal(run.prompt_tokens) * rate.prompt_per_million
        + Decimal(run.completion_tokens) * rate.completion_per_million
    ) / _PER_MILLION
    return cost.quantize(_QUANTUM)


def summarize(runs: Sequence[AgentRun], rates: Mapping[str, TokenRate]) -> UsageTotals:
    costs = [run_cost(run, rates) for run in runs]
    unpriced = sorted(
        {run.model or "unknown" for run, cost in zip(runs, costs, strict=True) if cost is None}
    )
    total: Decimal | None = None
    if not unpriced:
        total = sum((c for c in costs if c is not None), Decimal(0)).quantize(_QUANTUM)
    return UsageTotals(
        llm_calls=sum(run.llm_calls for run in runs),
        prompt_tokens=sum(run.prompt_tokens for run in runs),
        completion_tokens=sum(run.completion_tokens for run in runs),
        step_duration_ms=sum(run.duration_ms for run in runs),
        estimated_cost_usd=total,
        unpriced_models=tuple(unpriced),
    )
