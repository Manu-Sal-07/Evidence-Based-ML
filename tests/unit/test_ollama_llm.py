"""`OllamaLLM` — the first real, non-stub `LLMPort` adapter (ADR-010).

No real Ollama server involved: `httpx.MockTransport` intercepts the request
at the transport layer, which exercises the adapter's actual HTTP call shape
and error mapping without needing a live model — the same "assert on the real
code path, not a hand-rolled fake" argument `tests/security/test_sandbox_isolation.py`
makes for containers, scaled down to what a unit test can actually afford.
"""

from __future__ import annotations

import httpx
import pytest

from app.domain.llm import LLMError, LLMRequest, LLMUnavailableError
from app.infrastructure.llm.ollama import OllamaLLM


def _client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(base_url="http://localhost:11434", transport=handler)


def test_complete_returns_text_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = httpx.Request.read(request)
        import json

        payload = json.loads(body)
        assert payload["model"] == "llama3.2"
        assert payload["messages"] == [
            {"role": "system", "content": "you are a planner"},
            {"role": "user", "content": "plan this"},
        ]
        assert payload["stream"] is False
        return httpx.Response(
            200,
            json={
                "message": {"content": "the plan"},
                "prompt_eval_count": 42,
                "eval_count": 17,
            },
        )

    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model_standard="llama3.2",
        model_strong="llama3.2-strong",
        client=_client(httpx.MockTransport(handler)),
    )

    response = llm.complete(
        LLMRequest(system="you are a planner", user="plan this", tier="standard")
    )

    assert response.text == "the plan"
    assert response.usage.prompt_tokens == 42
    assert response.usage.completion_tokens == 17
    assert response.usage.model == "llama3.2"


def test_strong_tier_uses_the_strong_model() -> None:
    seen_models = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        payload = json.loads(httpx.Request.read(request))
        seen_models.append(payload["model"])
        return httpx.Response(200, json={"message": {"content": "ok"}})

    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model_standard="small",
        model_strong="big",
        client=_client(httpx.MockTransport(handler)),
    )

    llm.complete(LLMRequest(system="s", user="u", tier="strong"))

    assert seen_models == ["big"]


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_status_codes_raise_unavailable(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="server is busy")

    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model_standard="llama3.2",
        model_strong="llama3.2",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMUnavailableError):
        llm.complete(LLMRequest(system="s", user="u"))


def test_connection_failure_raises_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model_standard="llama3.2",
        model_strong="llama3.2",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMUnavailableError):
        llm.complete(LLMRequest(system="s", user="u"))


def test_model_not_found_raises_plain_llm_error_not_unavailable() -> None:
    """A 404 (an unpulled model) is a configuration mistake, not an outage —
    retrying it would not help, so it must not take the `NEEDS_LLM` degraded
    path a retryable failure does.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'ghost' not found"})

    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model_standard="ghost",
        model_strong="ghost",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMError) as exc_info:
        llm.complete(LLMRequest(system="s", user="u"))
    assert not isinstance(exc_info.value, LLMUnavailableError)


def test_unknown_tier_raises_without_calling_the_server() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should never be called for an unconfigured tier")

    llm = OllamaLLM(
        base_url="http://localhost:11434",
        model_standard="llama3.2",
        model_strong="llama3.2",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMError):
        llm.complete(LLMRequest(system="s", user="u", tier="ultra"))
