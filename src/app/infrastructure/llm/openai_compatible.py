"""An OpenAI-compatible adapter — the second real, non-stub `LLMPort`
implementation, for a **hosted** provider (ADR-010's other named path).

"OpenAI-compatible" rather than "Groq": Groq, Together, Fireworks,
OpenRouter, DeepSeek and several others all expose the same
`/chat/completions` wire format OpenAI popularised, differing only in base
URL, API key and model names — one adapter covers all of them, configured
entirely through `Settings`, with no provider-specific code anywhere.

Error mapping mirrors `ollama.py`'s: a connection failure or a 5xx/429 is
`LLMUnavailableError` (retryable — ADR-010's `NEEDS_LLM` degraded path); a 401
(bad key) or 404 (bad model name) is a plain `LLMError`, because retrying a
request signed with the same wrong key would fail identically forever.
"""

from __future__ import annotations

import httpx

from app.domain.llm import LLMError, LLMRequest, LLMResponse, LLMUnavailableError, LLMUsage

__all__ = ["OpenAICompatibleLLM"]

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OpenAICompatibleLLM:
    """Structurally typed against `LLMPort`, like `StubLLM` and `OllamaLLM`
    — neither inherits from the `Protocol` since nothing requires it to."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_standard: str,
        model_strong: str,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._models = {"standard": model_standard, "strong": model_strong}
        self._auth_header = {"Authorization": f"Bearer {api_key}"}
        # The key is set per-request below, not as a client-level default
        # header, so an injected test client (which supplies no headers of
        # its own) still exercises the exact line that attaches it — a
        # client-level default would make that line untestable through
        # dependency injection, the same gap a client-level header would
        # create for any adapter here.
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds
        )

    def complete(self, request: LLMRequest) -> LLMResponse:
        model = self._model_for(request.tier)
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }

        try:
            response = self._client.post(
                "/chat/completions", json=payload, headers=self._auth_header
            )
        except httpx.HTTPError as exc:
            raise LLMUnavailableError(f"provider is not reachable: {exc}") from exc

        if response.status_code in _RETRYABLE_STATUS:
            raise LLMUnavailableError(
                f"provider returned {response.status_code}: {response.text[:200]}"
            )
        if response.status_code != httpx.codes.OK:
            # Most commonly a 401 (bad or expired key) or a 404 (a model name
            # this provider does not serve) — a configuration mistake, not
            # an outage, so it does not take the retryable NEEDS_LLM path.
            raise LLMError(
                f"provider request failed ({response.status_code}): {response.text[:200]}"
            )

        data = response.json()
        choice = data["choices"][0]["message"]
        text = choice.get("content") or ""
        usage_data = data.get("usage") or {}
        usage = LLMUsage(
            prompt_tokens=usage_data.get("prompt_tokens", 0),
            completion_tokens=usage_data.get("completion_tokens", 0),
            model=model,
        )
        return LLMResponse(text=text, usage=usage)

    def _model_for(self, tier: str) -> str:
        try:
            return self._models[tier]
        except KeyError:
            raise LLMError(f"no model configured for tier {tier!r}") from None
