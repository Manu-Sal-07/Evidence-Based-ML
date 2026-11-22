# ADR-012 — LLM provider adapters: Ollama is the reference path, hosted is an accelerator

**Status:** Accepted · 2026-09-22 · amends ADR-010

## Context

ADR-010 established `LLMPort` and chose "hosted primary, Ollama for dev/CI". It shipped a port and a **stub only**, on the explicit grounds that "no provider can be verified in this environment, and unverified code that nobody has watched run is the pattern that got `create_session_factory` deleted in week 1."

Week 12 verified two. `infrastructure/llm/ollama.py` talks to a local Ollama server; `infrastructure/llm/openai_compatible.py` talks to anything speaking the `/chat/completions` format — Groq, Together, Fireworks, OpenRouter. Both are real, both were run end to end against the full graph, and the port needed no change to accommodate either.

That verification also tested ADR-010's central premise for the first time, and the premise turned out to be **half right**. This ADR records what was measured and what follows from it.

## The measurement

ADR-010 reasoned: "native structured output matters disproportionately here — constrained decoding produces valid `PlanSpec` JSON far more reliably than reprompting a small local model."

Run against `llama3.2` (3B, local), the planner failed — twice, on the first attempt and on the reprompt, with 27 validation errors each time. But the failure was not what the ADR predicted. The model produced **correct model keys and correct metrics in the wrong shape**: a flat object with a top-level `model_key`, where `PlanSpec` requires `model: {model_key: ...}`. It had understood the task and not the schema.

The system prompt described the rules in prose ("`model_key` must be one of…") and never showed the nesting. The fix was `agents/planner.py::_example_plan_json`: a worked example of the exact JSON shape, **built by dumping a real `PlanSpec` instance** rather than hand-typing a string, so it cannot drift from the schema it demonstrates. After that change the same 3B model produced a valid plan set on the **first attempt**. `openai/gpt-oss-120b` on Groq then did the same.

A second, smaller finding followed: the model chose `time_series_split` for a dataset with no time column, because the general rule ("if the problem has a time column, use time_series_split") left the negative case to inference. `_split_instruction` now restates the rule's *conclusion* for the specific problem. That fixed it too.

**So the observed failure was a prompt defect, not a capability ceiling.** A hosted model would have masked it rather than fixed it.

## Options

1. **Keep ADR-010 as written** — hosted primary, local for dev/CI.
2. **Local only** — drop the hosted adapter, guaranteeing a fully open-source stack.
3. **Both, with the open-source path as the reference** — Ollama is what the repository is documented and tested against; hosted providers are an optional accelerator selected by configuration.

## Decision

Option 3.

## Why

**Option 1 no longer matches the evidence.** Its justification was that small local models cannot produce valid structured output. The one time that was tested, the local model could — once the prompt showed it the shape. Keeping "hosted primary" would enshrine a conclusion the project has now measured against, which is exactly the kind of unfalsified claim this product exists to refuse.

**Option 2 is worse than it looks.** Hosted inference on open-weight models is genuinely faster — a full investigation completes in seconds on Groq versus minutes locally on this hardware, and an 18 GB model on an 8 GB GPU took 2m13s for a trivial prompt. Removing that option would cost real iteration speed to buy a purity the port already makes unnecessary.

**Option 3 is what the port was built for.** ADR-010's own reasoning was that "a provider SDK imported directly into agent code welds the most volatile dependency in the system to its core." Two adapters and zero agent changes is that claim, discharged. Provider choice is therefore a **deployment decision, not an architecture decision** — and this ADR's job is to say which deployment the project is *documented* around.

Ollama is that default because it is the one a stranger can run: no API key, no account, no cost, no network. A repository whose demo requires someone else's credentials is a repository most readers cannot evaluate.

## Consequences

- **`llm_provider` defaults to `stub`**, which fails loudly on the first call. A worker never told which provider to use must not quietly emit plausible output — `worker/composition.py::build_llm` enforces this, and a test asserts it.
- **Two adapters to maintain.** Both are ~90 lines, both are covered by unit tests using `httpx.MockTransport`, and neither is reachable from `domain/`.
- **The worked example is generated, not written.** `_example_plan_json` constructs a real `PlanSpec` and dumps it, so a schema change updates the prompt automatically. A hand-typed example would be a second description of the schema that nothing forces to agree with the first.
- **Groq is a commercial service and is not open source.** The models it serves are open-weight. This is stated in the README rather than glossed, and nothing in the system depends on it.
- **CI and tests never call a live model.** ADR-010's rule stands unchanged: the stub adapter, scripted per test.
- **`LLM_API_KEY` is required only for `openai_compatible`**, validated in the factory rather than in `Settings`, because a field that is conditionally required based on another field's value is a cross-field rule pydantic-settings expresses awkwardly.

## Revisit when

The evaluation harness shows a **measured** plan-quality gap between the local reference model and a hosted one — not an anecdotal one. The harness that would show it is week 5's labelled suite; extending it to score plan validity per provider is the work that would justify reopening this. Until that measurement exists, provider choice stays configuration.
