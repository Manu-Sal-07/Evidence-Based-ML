"""The `edml` command's composition root.

The audit core may not import an LLM adapter (import-linter), so this module, outside
`app.audit`, reads the environment, builds the adapter and injects it into the CLI. It is also
where "the default is `stub`, which fails loud" (ADR-012) is honoured for the CLI: with
`--llm` and no provider configured the command stops with a precise message instead of
quietly producing nothing.

    EDML_LLM_PROVIDER = ollama | openai_compatible        (required for --llm)
    EDML_LLM_BASE_URL   default http://localhost:11434
    EDML_LLM_MODEL      default llama3.2
    EDML_LLM_API_KEY    required for openai_compatible
"""

from __future__ import annotations

import os

from app.audit import cli
from app.domain.llm import LLMPort

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"
TIMEOUT_SECONDS = 120.0


def build_llm_from_env(env: dict[str, str] | None = None) -> LLMPort:
    values = dict(os.environ if env is None else env)
    provider = values.get("EDML_LLM_PROVIDER", "")
    base_url = values.get("EDML_LLM_BASE_URL", DEFAULT_BASE_URL)
    model = values.get("EDML_LLM_MODEL", DEFAULT_MODEL)
    if provider == "ollama":
        from app.infrastructure.llm.ollama import OllamaLLM

        return OllamaLLM(
            base_url=base_url,
            model_standard=model,
            model_strong=model,
            timeout_seconds=TIMEOUT_SECONDS,
        )
    if provider == "openai_compatible":
        key = values.get("EDML_LLM_API_KEY")
        if not key:
            raise ValueError("EDML_LLM_PROVIDER=openai_compatible requires EDML_LLM_API_KEY")
        from app.infrastructure.llm.openai_compatible import OpenAICompatibleLLM

        return OpenAICompatibleLLM(
            base_url=base_url,
            api_key=key,
            model_standard=model,
            model_strong=model,
            timeout_seconds=TIMEOUT_SECONDS,
        )
    raise ValueError(
        "set EDML_LLM_PROVIDER to 'ollama' or 'openai_compatible' (there is no default model)"
    )


def main() -> None:
    cli.LLM_FACTORY = build_llm_from_env
    cli.main()


if __name__ == "__main__":
    main()
