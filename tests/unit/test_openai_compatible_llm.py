"""`OpenAICompatibleLLM` — the hosted-provider side of ADR-010, covering
Groq, Together, Fireworks, OpenRouter and anything else speaking the same
`/chat/completions` wire format.

Same approach as `test_ollama_llm.py`: `httpx.MockTransport` intercepts the
request at the transport layer, exercising the adapter's real HTTP call
shape and error mapping with no live provider or network involved.
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.domain.llm import LLMError, LLMRequest, LLMUnavailableError
from app.infrastructure.llm.openai_compatible import OpenAICompatibleLLM


def _client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(base_url="https://api.groq.com/openai/v1", transport=handler)


def test_complete_sends_the_bearer_token_and_returns_text_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer sk-test-key"
        payload = json.loads(httpx.Request.read(request))
        assert payload["model"] == "llama-3.1-8b-instant"
        assert payload["messages"] == [
            {"role": "system", "content": "you plan experiments"},
            {"role": "user", "content": "plan this"},
        ]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "the plan"}}],
                "usage": {"prompt_tokens": 55, "completion_tokens": 12},
            },
        )

    llm = OpenAICompatibleLLM(
        base_url="https://api.groq.com/openai/v1",
        api_key="sk-test-key",
        model_standard="llama-3.1-8b-instant",
        model_strong="llama-3.3-70b-versatile",
        client=_client(httpx.MockTransport(handler)),
    )

    response = llm.complete(
        LLMRequest(system="you plan experiments", user="plan this", tier="standard")
    )

    assert response.text == "the plan"
    assert response.usage.prompt_tokens == 55
    assert response.usage.completion_tokens == 12
    assert response.usage.model == "llama-3.1-8b-instant"


def test_strong_tier_uses_the_strong_model() -> None:
    seen_models = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(httpx.Request.read(request))
        seen_models.append(payload["model"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    llm = OpenAICompatibleLLM(
        base_url="https://api.groq.com/openai/v1",
        api_key="sk-test-key",
        model_standard="small",
        model_strong="big",
        client=_client(httpx.MockTransport(handler)),
    )

    llm.complete(LLMRequest(system="s", user="u", tier="strong"))

    assert seen_models == ["big"]


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retryable_status_codes_raise_unavailable(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, text="rate limited or overloaded")

    llm = OpenAICompatibleLLM(
        base_url="https://api.groq.com/openai/v1",
        api_key="sk-test-key",
        model_standard="m",
        model_strong="m",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMUnavailableError):
        llm.complete(LLMRequest(system="s", user="u"))


def test_connection_failure_raises_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    llm = OpenAICompatibleLLM(
        base_url="https://api.groq.com/openai/v1",
        api_key="sk-test-key",
        model_standard="m",
        model_strong="m",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMUnavailableError):
        llm.complete(LLMRequest(system="s", user="u"))


def test_bad_api_key_raises_plain_llm_error_not_unavailable() -> None:
    """A 401 means the key is wrong — retrying with the same key would fail
    identically forever, so this must not take the retryable `NEEDS_LLM`
    degraded path a real outage does.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid api key"})

    llm = OpenAICompatibleLLM(
        base_url="https://api.groq.com/openai/v1",
        api_key="sk-wrong",
        model_standard="m",
        model_strong="m",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMError) as exc_info:
        llm.complete(LLMRequest(system="s", user="u"))
    assert not isinstance(exc_info.value, LLMUnavailableError)


def test_unknown_tier_raises_without_calling_the_server() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should never be called for an unconfigured tier")

    llm = OpenAICompatibleLLM(
        base_url="https://api.groq.com/openai/v1",
        api_key="sk-test-key",
        model_standard="m",
        model_strong="m",
        client=_client(httpx.MockTransport(handler)),
    )

    with pytest.raises(LLMError):
        llm.complete(LLMRequest(system="s", user="u", tier="ultra"))
