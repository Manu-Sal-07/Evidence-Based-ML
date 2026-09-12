"""A deterministic stub adapter.

ADR-010: "tests use a recorded/stub adapter. No test hits a live model." This
is that adapter, and it is the only one week 6 ships — a hosted or Ollama
adapter written now could not be exercised against a real server in this
environment, and unverified code that nobody has watched run is the pattern
that got `create_session_factory` deleted in week 1.

What makes this useful rather than a mock: it is **scripted, not clever**. It
returns responses from a queue in order, so a test can stage exactly the
sequence it wants to exercise — a malformed response followed by a good one,
to drive the reprompt-once path; two malformed ones, to drive the hard fail;
a provider outage, to drive `NEEDS_LLM`.

It deliberately does not try to generate a plausible plan. A stub that
produced realistic output would make tests pass for reasons nobody chose, and
the thing under test here is the *policy* around the call — validate,
reprompt once, fail — not the model.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

from app.domain.llm import LLMRequest, LLMResponse, LLMUnavailableError, LLMUsage


class StubLLM:
    """Returns queued responses in order; records what it was asked.

    Recording the requests is what lets a test assert on the *prompt* — in
    particular that dataset content was passed as delimited data and not
    interpolated into the instructions, which is a security property
    (CLAUDE.md §6) and therefore needs a test rather than a convention.
    """

    def __init__(
        self,
        responses: Iterable[str | Exception] | None = None,
        *,
        usage: LLMUsage | None = None,
    ) -> None:
        self._responses: deque[str | Exception] = deque(responses or [])
        self._usage = usage or LLMUsage(prompt_tokens=100, completion_tokens=200, model="stub")
        self.requests: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._responses:
            # Loudly, rather than returning something empty. A stub that runs
            # dry mid-test and answers "" would surface as a confusing
            # validation failure several layers away from the real cause.
            raise LLMUnavailableError("stub LLM has no responses left to give")

        nxt = self._responses.popleft()
        if isinstance(nxt, Exception):
            raise nxt
        return LLMResponse(text=nxt, usage=self._usage)

    @property
    def call_count(self) -> int:
        return len(self.requests)
