"""Ollama adapter — ADR-010's dev/CI path: a real provider, no API key, no
external network call.

The first non-stub `LLMPort` implementation. Week 6 shipped the port and a
stub only, "because no provider can be verified in this environment" — this
is that verification, once a local Ollama server made it possible.

Errors are split by what a caller can do about them, exactly as the port's
own docstrings distinguish: a connection failure or a 5xx/429 means the
server is down or overloaded, which is what parks an investigation in
`NEEDS_LLM` (retryable, ADR-010's degraded mode); any other HTTP error (400,
404 — most often an unpulled model) means this request or this configuration
is wrong, which retrying would not fix, so it is a plain `LLMError` instead.
"""

from __future__ import annotations

import httpx

from app.domain.llm import LLMError, LLMRequest, LLMResponse, LLMUnavailableError, LLMUsage

__all__ = ["OllamaLLM"]

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class OllamaLLM:
    """The `LLMPort` adapter — structurally typed, like `StubLLM`; neither
    inherits from the `Protocol` since nothing requires it to."""

    def __init__(
        self,
        *,
        base_url: str,
        model_standard: str,
        model_strong: str,
        timeout_seconds: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._models = {"standard": model_standard, "strong": model_strong}
        # Own the client unless one is injected (tests pass a `MockTransport`
        # client) — `httpx.Client` pools connections, so one instance per
        # adapter instance is the right lifetime, not one per call.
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
            # Ollama streams by default; the port returns one complete
            # response, so streaming would only add reassembly work for no
            # benefit a synchronous caller can use.
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
            },
        }

        try:
            response = self._client.post("/api/chat", json=payload)
        except httpx.HTTPError as exc:
            # DNS failure, connection refused, timeout — the server side of
            # ADR-010's "provider could not be reached".
            raise LLMUnavailableError(f"ollama is not reachable: {exc}") from exc

        if response.status_code in _RETRYABLE_STATUS:
            raise LLMUnavailableError(
                f"ollama returned {response.status_code}: {response.text[:200]}"
            )
        if response.status_code != httpx.codes.OK:
            # Most commonly a 404 for a model that was never `ollama pull`ed
            # — a configuration mistake, not an outage, so it is not
            # retryable and does not get the NEEDS_LLM degraded path.
            raise LLMError(f"ollama request failed ({response.status_code}): {response.text[:200]}")

        data = response.json()
        text = data.get("message", {}).get("content", "")
        usage = LLMUsage(
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            model=model,
        )
        return LLMResponse(text=text, usage=usage)

    def _model_for(self, tier: str) -> str:
        try:
            return self._models[tier]
        except KeyError:
            raise LLMError(f"no Ollama model configured for tier {tier!r}") from None
