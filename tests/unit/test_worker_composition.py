"""`build_llm` — resolving `settings.llm_provider` to a real adapter.

The one thing worth a test here: the default must stay the loud-failing
empty stub. A worker that silently picked up a real provider nobody asked
for would be exactly the "quietly produced plausible fake output" failure
mode `build_registry`'s own docstring warns against.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.infrastructure.llm.ollama import OllamaLLM
from app.infrastructure.llm.openai_compatible import OpenAICompatibleLLM
from app.infrastructure.llm.stub import StubLLM
from app.worker.composition import build_llm


def _settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,  # never let the developer's own .env leak into this test
        database_url="postgresql+psycopg://u:p@localhost:5432/db",
        jwt_secret="x" * 32,
        redis_url="redis://localhost:6379/0",
        s3_endpoint_url="http://localhost:9000",
        s3_access_key="k",
        s3_secret_key="s",
        **overrides,  # type: ignore[arg-type]
    )


def test_default_provider_is_the_empty_stub() -> None:
    llm = build_llm(_settings())

    assert isinstance(llm, StubLLM)
    assert llm.call_count == 0


def test_ollama_provider_is_wired_from_settings() -> None:
    llm = build_llm(
        _settings(
            llm_provider="ollama",
            llm_base_url="http://example:11434",
            llm_model_standard="small-model",
            llm_model_strong="big-model",
        )
    )

    assert isinstance(llm, OllamaLLM)
    assert llm._model_for("standard") == "small-model"
    assert llm._model_for("strong") == "big-model"


def test_openai_compatible_provider_is_wired_from_settings() -> None:
    llm = build_llm(
        _settings(
            llm_provider="openai_compatible",
            llm_base_url="https://api.groq.com/openai/v1",
            llm_api_key="sk-test",
            llm_model_standard="small-model",
            llm_model_strong="big-model",
        )
    )

    assert isinstance(llm, OpenAICompatibleLLM)
    assert llm._model_for("standard") == "small-model"
    assert llm._model_for("strong") == "big-model"


def test_openai_compatible_provider_without_a_key_fails_at_boot() -> None:
    """Dies at boot with a precise message, per `config.py`'s own rule for
    every setting — not a request-time surprise on the first LLM call."""
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        build_llm(_settings(llm_provider="openai_compatible", llm_api_key=None))
