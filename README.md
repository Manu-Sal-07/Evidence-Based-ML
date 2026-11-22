# Evidence-Driven ML

**Plan. Execute. Challenge. Decide.**

A multi-agent system that helps decide whether an ML result should be
**trusted** — not one that trains models for you.

Training a model is easy. Knowing whether the number it produced means
anything is the hard part, and it is where most tabular ML goes wrong:
leakage, the wrong validation strategy, a metric that flatters an imbalanced
target, no baseline to measure against, and a conclusion nobody can trace
back to a measurement.

---

## The demo, in one paragraph

Upload a customer-churn CSV. The system profiles it, runs four leakage
detectors against the target you named, and **refuses to let a plan train on
a column that leaks**. It proposes two or three experiment plans, explains
them, and waits for you to approve one — it will not execute on its own.
Training runs in a locked-down container. Then a Skeptic challenges the
result with deterministic checks (baseline present? improvement significant?
folds consistent?), a **deterministic policy** turns those findings into a
verdict, and a Decision records a recommendation, a confidence, the
trade-offs, the limitations, and the evidence it cites.

The point is not the model. The point is that every claim has a citation, and
the parts that decide anything are ordinary Python that you can read.

---

## The one idea

```
The LLM proposes, reasons and explains.
Deterministic code calculates, validates and decides.
Security code enforces.
Sandboxes constrain.
Humans approve.
The Skeptic challenges.
Evidence supports.
```

An LLM never enforces anything here — not permissions, not limits, not
verdicts. It writes prose and proposes structured documents; everything that
decides is deterministic and tested. The Skeptic's verdict is a pure function
of `Finding` objects. The recommendation is computed from the verdict. If the
model provider is down, profiling, leakage detection, training, metrics and
evidence all still work.

---

## Architecture

```
Browser ─→ Caddy (TLS) ─→ FastAPI ─┬─→ PostgreSQL   (system of record + job queue)
                                    ├─→ Redis        (rate limits + cache only)
                                    └─→ MinIO / S3   (dataset bytes)
                                            │
                          jobs (SKIP LOCKED)│
                                            ▼
                                        Worker ──→ LangGraph
                                            │         understand → investigate →
                                            │         plan → [PAUSE for approval] →
                                            │         execute → evidence → skeptic → decide
                                            ▼
                                     Docker sandbox   (--network=none, --cap-drop=ALL,
                                                       read-only rootfs, non-root,
                                                       memory/cpu/pid limits)
```

Two processes (`api`, `worker`), one modular monolith. Expensive work never
runs inside an HTTP request — uploads and approvals return `202 Accepted` and
a job id.

**Reading the code:** `domain/` is pure and imports nothing external (enforced
in CI by nine import-linter contracts). `application/` holds use cases,
`infrastructure/` holds adapters, `agents/` holds the graph, `ml/` is pure
statistics, `sandbox/` is the isolation boundary.

---

## Quickstart

Requires Docker, Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
git clone <this repo> && cd evidence-driven-ml
cp .env.example .env            # then set JWT_SECRET
docker compose up -d            # postgres, redis, minio, prometheus, grafana
uv sync
uv run alembic upgrade head
docker build -f deploy/sandbox.Dockerfile -t evidence-driven-ml-sandbox:dev .
```

Then, in three terminals:

```sh
uv run uvicorn app.api.main:create_app --factory --host 0.0.0.0 --port 8000
uv run python -m app.worker
cd frontend && npm install && npm run dev
```

Open <http://localhost:5173>.

### Giving it a model

The graph's planning, Skeptic narration and Decision nodes need an LLM. The
default provider is `stub`, which **fails loudly** rather than inventing
output. The fully open-source path is [Ollama](https://ollama.com):

```sh
ollama pull llama3.2
# in .env:
LLM_PROVIDER=ollama
```

Any OpenAI-compatible hosted provider (Groq, Together, Fireworks, OpenRouter)
also works and is much faster — see [ADR-012](docs/decisions/012-llm-provider-adapters.md)
for why Ollama is nonetheless the reference path.

---

## What is actually measured

This project's own rule is that no performance or quality claim ships without
a measurement behind it, so here are the numbers and where they came from.

**Leakage detection** — recall **1.000**, precision **0.857** across a
12-dataset labelled suite that is half clean on purpose. CI fails if either
drops. `scripts/evaluate_leakage_detectors.py`.

**Read API under load** — p95 of **27 ms** at 100 concurrent users, against a
200 ms target, with zero failures. At 250 users it **collapses**: throughput
falls, CPU falls, and 43.9 % of requests fail, because the database
connection pool (10 connections) saturates and `sqlalchemy.exc.TimeoutError`
surfaces as a 500. The full write-up, including the fact that this
**falsified a prediction the project had written down** in ADR-011, is in
[docs/deploy/load-test-results.md](docs/deploy/load-test-results.md).

That last one is the honest shape of this repository: the ADR guessed the
threadpool would bind first, said "including if we turn out to be wrong," and
was wrong. Writing the prediction down is what made it findable.

---

## Security

Every endpoint answers: who can call it, how are they authenticated and
authorized, can they reach another user's resource, can the input be hostile,
should it be rate limited. `tests/security/` is a first-class package and
**a PR adding an endpoint without an authorization test does not merge.**

- Missing and forbidden collapse to the same 404, so ids cannot be enumerated
- argon2id passwords; access JWT in memory, rotating refresh cookie with
  reuse detection; identity re-read from the database on every request so
  revocation is immediate
- Dataset content is passed to models as delimited, labelled **data**, never
  concatenated into instructions — and nothing the model returns is trusted
  regardless: it must survive an allow-list and a validator
- CSV parsing happens **inside the sandbox**, not in the worker
- `model_key` is an allow-listed string resolved by a factory; nothing
  user- or LLM-supplied ever reaches `importlib`

The honest weakness, stated where it will be read: the worker talks to the
Docker socket, which is root-equivalent on the host.
[`threat-model.md`](docs/security/threat-model.md) §95 records it as an
accepted residual risk with a closing condition.

---

## Documentation

| | |
|---|---|
| [`CONTEXT.md`](CONTEXT.md) | the original specification |
| [`00 scope and plan.md`](00%20scope%20and%20plan.md) | what was cut from it, and why |
| [`01 roadmap.md`](01%20roadmap.md) | what is left, and every verified gap |
| [`docs/architecture/`](docs/architecture/) | HLD, data model, DDL |
| [`docs/security/threat-model.md`](docs/security/threat-model.md) | trust boundaries, STRIDE, and the test each mitigation names |
| [`docs/decisions/`](docs/decisions/) | ADRs 001–012, each with a "revisit when" |
| [`docs/learning/`](docs/learning/) | notes written while building |

---

## Not built, on purpose

Kubernetes, Kafka, microservices, a service mesh, multi-region, a vector
database, AutoML, a model registry, deep learning. Each was considered and
each has a recorded reason. The rule: *what requirement does this solve
today?* — "it might be useful later" is a no.

---

## Licensing note

MIT (see [LICENSE](LICENSE)). The stack is open source with one exception
worth naming rather than glossing: **Redis 7.4+ is RSALv2/SSPL —
source-available, not OSI-approved open source.**
[Valkey](https://valkey.io) (BSD-3) is a drop-in replacement if strict OSI
licensing matters to you, and `redis:8-alpine` is AGPL-3.0. Everything else
— PostgreSQL, MinIO, Prometheus, Grafana, Caddy, Ollama, Locust — is OSI
open source.
