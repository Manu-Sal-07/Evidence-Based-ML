"""`domain/usage.py`: tokens to money, and the two claims it refuses to make."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

from app.domain.entities import AgentRun
from app.domain.usage import TokenRate, run_cost, summarize

_RATES = {
    "llama-3.3-70b-versatile": TokenRate(
        prompt_per_million=Decimal("0.59"), completion_per_million=Decimal("0.79")
    )
}


def _run(
    *,
    node: str = "generate_plans",
    kind: str = "LLM",
    model: str | None = "llama-3.3-70b-versatile",
    prompt: int = 0,
    completion: int = 0,
    duration_ms: int = 10,
) -> AgentRun:
    return AgentRun(
        id=uuid4(),
        investigation_id=uuid4(),
        node=node,
        kind=kind,  # type: ignore[arg-type]
        status="OK",
        duration_ms=duration_ms,
        started_at=datetime.now(UTC),
        llm_calls=1 if prompt or completion else 0,
        prompt_tokens=prompt,
        completion_tokens=completion,
        model=model,
    )


def test_a_priced_step_costs_tokens_times_rate() -> None:
    # 1M prompt at $0.59 + 500k completion at $0.79 = 0.59 + 0.395
    cost = run_cost(_run(prompt=1_000_000, completion=500_000), _RATES)
    assert cost == Decimal("0.985000")


def test_a_step_that_spent_no_tokens_cost_exactly_zero() -> None:
    """A fact, not an assumption — this is what every DETERMINISTIC row is."""
    assert run_cost(_run(kind="DETERMINISTIC", model=None), _RATES) == Decimal(0)


def test_an_unpriced_model_has_an_unknown_cost_not_a_zero_one() -> None:
    """Zero would be a claim that the call was free. True of Ollama, false of
    every hosted provider, and this function cannot tell which is which."""
    assert run_cost(_run(model="some-hosted-model", prompt=10, completion=10), _RATES) is None


def test_small_calls_are_not_rounded_to_zero() -> None:
    """Six places: a 400-token call at small-model prices is fractions of a
    cent, and rounding it to $0.00 would be the zero claim by the back door."""
    cost = run_cost(_run(prompt=300, completion=100), _RATES)
    assert cost == Decimal("0.000256")
    assert cost > 0


def test_one_unpriced_step_makes_the_total_unknown_and_names_the_model() -> None:
    """A partial sum presented as a total understates, quietly."""
    totals = summarize(
        [
            _run(prompt=1_000_000),
            _run(model="mystery", prompt=5, completion=5),
            _run(kind="DETERMINISTIC", model=None),
        ],
        _RATES,
    )
    assert totals.estimated_cost_usd is None
    assert totals.unpriced_models == ("mystery",)
    assert totals.prompt_tokens == 1_000_005


def test_a_fully_priced_investigation_has_a_total() -> None:
    totals = summarize(
        [_run(prompt=1_000_000), _run(kind="DETERMINISTIC", model=None, duration_ms=5000)],
        _RATES,
    )
    assert totals.estimated_cost_usd == Decimal("0.590000")
    assert totals.unpriced_models == ()


def test_step_duration_is_a_sum_of_steps_not_wall_clock() -> None:
    """Two days at the approval pause were a human's time, not the system's."""
    totals = summarize(
        [_run(duration_ms=100), _run(kind="DETERMINISTIC", model=None, duration_ms=250)], _RATES
    )
    assert totals.step_duration_ms == 350


def test_an_investigation_with_no_runs_yet_costs_zero() -> None:
    totals = summarize([], _RATES)
    assert totals.estimated_cost_usd == Decimal(0)
    assert totals.llm_calls == 0
