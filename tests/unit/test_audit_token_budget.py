"""The budget is a limit, not a report: it refuses before spending, never after."""

from __future__ import annotations

import threading

import pytest

from app.audit.llm.budget import TokenBudgetLLM
from app.domain.llm import LLMBudgetExceededError, LLMRequest, LLMUnavailableError, LLMUsage
from app.infrastructure.llm.stub import StubLLM


def _req(user: str = "hi", out: int = 100) -> LLMRequest:
    return LLMRequest(system="s", user=user, max_output_tokens=out)


def _llm(n: int = 5, used: tuple[int, int] = (10, 20)) -> StubLLM:
    return StubLLM(["ok"] * n, usage=LLMUsage(prompt_tokens=used[0], completion_tokens=used[1]))


def test_actual_usage_replaces_the_reservation() -> None:
    budget = TokenBudgetLLM(_llm(), max_tokens=1000)

    budget.complete(_req())

    assert budget.spent == 30 and budget.remaining == 970 and budget.calls == 1


def test_a_call_whose_worst_case_does_not_fit_is_refused_before_the_provider_is_called() -> None:
    inner = _llm()
    budget = TokenBudgetLLM(inner, max_tokens=50)

    with pytest.raises(LLMBudgetExceededError):
        budget.complete(_req(out=100))

    assert inner.call_count == 0, "nothing may be spent on a refused call"
    assert budget.spent == 0


def test_the_budget_runs_out_after_enough_calls_and_then_refuses() -> None:
    budget = TokenBudgetLLM(_llm(), max_tokens=200)

    calls = 0
    with pytest.raises(LLMBudgetExceededError):
        for _ in range(50):
            budget.complete(_req(out=60))
            calls += 1

    assert 1 <= calls < 50 and budget.spent <= 200


def test_a_failed_call_costs_nothing() -> None:
    budget = TokenBudgetLLM(StubLLM([LLMUnavailableError("down")]), max_tokens=500)

    with pytest.raises(LLMUnavailableError):
        budget.complete(_req())

    assert budget.spent == 0 and budget.calls == 0


def test_a_long_prompt_is_counted_pessimistically() -> None:
    budget = TokenBudgetLLM(_llm(), max_tokens=1000)

    with pytest.raises(LLMBudgetExceededError):
        budget.complete(_req(user="x" * 3000, out=100))  # ~1000 prompt + 100 > 1000


def test_concurrent_calls_cannot_jointly_overspend() -> None:
    inner = StubLLM(["ok"] * 40, usage=LLMUsage(prompt_tokens=10, completion_tokens=10))
    budget = TokenBudgetLLM(inner, max_tokens=300)
    refused: list[bool] = []

    def worker() -> None:
        try:
            budget.complete(_req(out=100))
        except LLMBudgetExceededError:
            refused.append(True)

    threads = [threading.Thread(target=worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert budget.spent <= 300 and refused, "some of the 12 must have been refused"


def test_a_nonpositive_budget_is_rejected() -> None:
    with pytest.raises(ValueError):
        TokenBudgetLLM(_llm(), max_tokens=0)
