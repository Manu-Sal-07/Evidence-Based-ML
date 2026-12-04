"""A per-audit token budget, enforced at the `LLMPort` boundary.

The budget is a *limit*, not a report: `complete` refuses **before** calling the provider when
the worst case for this call would not fit, so an audit can never overspend by one large
request. It wraps any `LLMPort` and is itself one, so no node knows a budget exists; a node
that is refused simply gets `LLMBudgetExceededError` (already defined by the port) and the
audit continues without that node's prose. Spending is deterministic bookkeeping from the
provider's own usage numbers; the model is never asked how much it has used.

Worst case for a call = an estimate of the prompt plus the full `max_output_tokens`. The
prompt estimate is `len(text) / 3`, deliberately pessimistic (English averages ~4 characters
per token; code and JSON are denser), because under-estimating is the failure that overspends.
After the call the *actual* usage replaces the estimate.
"""

from __future__ import annotations

import math
import threading

from app.domain.llm import LLMBudgetExceededError, LLMPort, LLMRequest, LLMResponse

#: Characters per token used for the pre-call estimate. Lower = more conservative.
CHARS_PER_TOKEN = 3.0


class TokenBudgetLLM:
    def __init__(self, inner: LLMPort, *, max_tokens: int) -> None:
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self._inner = inner
        self._max = max_tokens
        self._spent = 0
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def spent(self) -> int:
        return self._spent

    @property
    def remaining(self) -> int:
        return max(self._max - self._spent, 0)

    @property
    def calls(self) -> int:
        return self._calls

    @staticmethod
    def _estimate(request: LLMRequest) -> int:
        prompt = math.ceil((len(request.system) + len(request.user)) / CHARS_PER_TOKEN)
        return prompt + request.max_output_tokens

    def complete(self, request: LLMRequest) -> LLMResponse:
        worst_case = self._estimate(request)
        with self._lock:
            if worst_case > self._max - self._spent:
                raise LLMBudgetExceededError(
                    f"this call could use up to {worst_case} tokens but {self.remaining} remain "
                    f"of {self._max}"
                )
            # Reserve the worst case now so a concurrent call cannot also pass the check.
            self._spent += worst_case
        try:
            response = self._inner.complete(request)
        except Exception:
            with self._lock:
                self._spent -= worst_case  # a call that never completed cost nothing
            raise
        actual = response.usage.total_tokens
        with self._lock:
            self._spent += actual - worst_case
            self._calls += 1
        return response
