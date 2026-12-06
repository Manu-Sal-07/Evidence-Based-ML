# Evidence-Driven ML

**`edml audit your_notebook.ipynb` — find out whether your model's score is real, with proof.**

---

## What this is

A command-line auditor for machine-learning notebooks. You point it at the
notebook you already wrote. It runs your pipeline once under instrumentation,
works out how you split, transformed and scored, then **reruns your pipeline
with each suspected problem fixed** and reports the measured change in your
score.

Not a linter. Not a model trainer. An auditor.

```
$ edml audit fit_before_split.ipynb

Verdict: INFLATED
Claimed 0.7985 -> corrected 0.6013
  [CONFIRMED] MOVE_TRANSFORMERS_INTO_FOLDS (drop +0.198)
Report written to .../edml_report.html
```

That notebook fitted its scaler on all the rows before splitting. The audit
did not *warn* about it — it moved the transformers inside the folds, reran
the pipeline, and measured the 0.198 the mistake was worth.

## The goal

**Other tools flag possible leakage. This one proves it, by rerunning your
pipeline with the leak removed and measuring the drop.**

That is the whole thesis. A warning costs the reader nothing to ignore, and
most leakage warnings are ignored, because a static check cannot tell a real
leak from a strong feature. A measured number — *your* 0.80 is a 0.60 — is an
argument that survives contact with a sceptical reviewer, and it is exactly
what the tool is built to produce.

The broader project goal, under that: **a system that helps decide whether an
ML result should be trusted**, in which the parts that *decide* anything are
ordinary, readable, tested Python — never a language model.

## Who it is for

Anyone who has to believe, or disbelieve, a number in a notebook: the person
who trained the model and wants to know before their lead does, the reviewer
of a take-home or a thesis, a CI job that should fail a pull request whose
validation score just became impossible.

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

An LLM never enforces or decides anything here — not a verdict, not a limit,
not a permission. It suggests which column *name* looks like it was recorded
after the outcome, and it writes the prose explanation. Every verdict is a
pure function of measured `Finding` objects. The LLM is **off unless you pass
`--llm`**, and without it the audit is deterministic end to end.

---

## How it works — capture and reconstruct

**We never rewrite your code.** Rewriting arbitrary notebook code with AST
edits or an LLM breaks on the first unusual notebook, and an LLM-written
rewrite cannot be trusted to have changed only one thing. Instead we capture
the real objects at runtime and rerun them through **our own fixed executor**.

```
Your code runs ONCE; every rerun after that uses our executor

 [1 Trace]*  ->  [2 Reconstruct]  ->  [3 Inspect]  ->  [4 Intervene]*  ->  [5 Judge]
  your code,      canonical form,     code, data and    allow-listed       deterministic
  under hooks     replayed to         evaluation        fixes only,        verdict policy
  that log every  prove fidelity      checks ->         paired repeated    + corrected
  fit/split/score within 0.005        hypotheses        CV                 score
        |                                                                       |
        v                                                                       v
   PipelineTrace (JSON) + capture artifact                 edml_report.html / .md
   * = runs in a sandbox; the artifact is                  edml_result.json + exit code
       unpickled ONLY there                                edml_fixed_pipeline.py
```

1. **Trace.** Hooks wrap `train_test_split`, the CV splitters,
   `cross_val_score`, the search CVs, every estimator's `fit`/`transform`/
   `predict` (from `sklearn.utils.all_estimators()`, plus the xgboost and
   lightgbm wrappers), imblearn's `fit_resample` and the metric functions.
   Each call is logged with row counts, column names and a data fingerprint.
2. **Reconstruct.** Build a canonical pipeline from the trace and **replay it
   unchanged**. If the replay does not reproduce your claimed score within
   0.005, structural findings are reported `UNVERIFIABLE` rather than guessed
   at. The report always states how much of the pipeline was reconstructed.
3. **Inspect.** Deterministic checks on the trace and the captured frame —
   transformer fitted before the split, resampling before the split, entity
   in both train and test, time ordering violated, duplicate rows across the
   split, target copy, identifier column, no baseline, unstable across seeds.
   Each emits a `Hypothesis` bound to one allow-listed intervention.
4. **Intervene.** Each hypothesis becomes an `InterventionSpec` — a
   declarative document, `extra="forbid"`, chosen from an allow-list, never
   generated code. Runs use paired repeated CV, so each change comes with a
   confidence interval from a hand-rolled exact paired t-test.
5. **Judge.** A deterministic policy labels each finding `CONFIRMED`,
   `SUSPECTED` or `CLEARED`, labels the claimed score `TRUSTWORTHY`,
   `INFLATED` or `UNVERIFIABLE`, and computes a corrected estimate by
   applying the confirmed fixes in a fixed order.

**The honest limit:** feature engineering written in plain pandas before the
first sklearn `fit` (a rolling mean over the whole dataset, say) is already
baked into the captured frame, so its *structure* cannot be intervened on.
Those findings stay `SUSPECTED` unless a data-level intervention confirms them.

---

## What it catches, measured

A benchmark of **33 labelled cases** — 25 with a planted bug, 8 clean on
purpose — scored by a pure scorer against a truth file (ADR-020):

| | edml | Deepchecks 0.19.1 |
|---|---|---|
| Detection recall | **0.926** | 0.370 |
| Confirmed precision | **1.000** | 0.313 |
| False alarms on the 8 clean cases | **0 of 8** | 7 of 8 |
| Gave a corrected score at all | **25 of 25** | 0 of 25 |
| Median error vs. the known true score | **0.008** | 0.266 |
| Cases that errored | 0 | 0 |
| Median wall-clock per case | 28 s | 39 s |

Read that fifth row precisely: when a system offers no corrected score, the
scorer scores the **claimed** number instead (`benchmark/score.py`, the
`estimate if estimate is not None else t.claimed_score` fallback). So 0.266
is not Deepchecks' estimation error — it is how much inflation you are still
carrying after it has run, because it never produces a corrected figure. The
0.008 is a real estimation error, measured against a known true score.

Per family, edml: `FIT_BEFORE_SPLIT` 4/4, `RESAMPLE_BEFORE_SPLIT` 4/4,
`TIME_ORDER_VIOLATED` 4/4, `DUPLICATES_ACROSS_SPLIT` 3/3,
`ENTITY_OVERLAP` 3/4, `POST_OUTCOME_COLUMN` 3/4. CI fails if any of these
regress. `benchmark/baseline.json`, reproduced by `benchmark/run.py`.

**Read the Deepchecks column fairly.** It is a data-validation suite, not a
pipeline auditor, so most of what this benchmark plants is outside what it
set out to do: it inspects the dataset it is handed and cannot see that a
scaler was fitted before the split, because that is a fact about the *code*,
not the frame. The 7-of-8 false-alarm rate is the same story from the other
side — it flags a strong feature on a clean case because, with no
intervention to run, flagging is all it can do. That gap *is* the thesis of
this project, which is why the comparison is here; it is not a claim that
Deepchecks is badly built.

The third system — **a frontier model alone**, given the notebook and asked
to find the bug — is built but has no committed numbers yet. The week-6 gate
turns on it, so it is deliberately not previewed here.

One honest note about the harness: it mis-scores *silently* when the
Deepchecks interpreter path is wrong. Every case records as an error, the
scorer counts an error as a miss, and the result is a complete-looking score
file in which Deepchecks appears to have missed everything. The first run of
this table was exactly that, at a fake recall of 0.037. `error_rate` is the
only field that tells the two apart — check it before reading anything else.

---

## Quickstart

Python 3.12 and [uv](https://docs.astral.sh/uv/). **No** Docker, Postgres or
Redis needed for an audit.

```sh
git clone https://github.com/Manu-Sal-07/Evidence-Based-ML.git
cd evidence-driven-ml
uv sync
uv run edml audit path/to/your_notebook.ipynb
```

Or build the wheel and install it into the environment the notebook itself
runs in — which is the point, because then your own package versions are the
ones under audit:

```sh
uv build --wheel
pip install dist/edml-*.whl
edml audit your_notebook.ipynb
```

Not yet on PyPI.

### Useful flags

| | |
|---|---|
| `--docker` | run the notebook and the capture analysis in containers. **Use this for code you did not write.** |
| `--out DIR` | where the report files go |
| `--json` | print the result as JSON, write no files |
| `--repeats N` | paired repeats per intervention (default 10) |
| `--llm` / `--llm-budget` | add model-written explanations (prose only) under a hard token budget |
| `--no-ask` | never prompt; take the inferred metadata |

### Exit codes, so CI can block

`0` trustworthy · `1` inflated · `2` unverifiable · `3` audit error.

### Other front ends

```sh
%load_ext app.audit.magic      # in Jupyter, then:  %audit  (audits the cells you have run)
edml-mcp                       # MCP server exposing audit_pipeline(path)
```

### Giving it a model (optional)

There is no default provider: `--llm` without `EDML_LLM_PROVIDER` **fails
loudly** rather than inventing output. The fully open-source path is
[Ollama](https://ollama.com):

```sh
ollama pull llama3.2
EDML_LLM_PROVIDER=ollama edml audit nb.ipynb --llm
```

Any OpenAI-compatible provider works too and is much faster —
[ADR-012](docs/decisions/012-llm-provider-adapters.md) says why Ollama is
nonetheless the reference path.

---

## Trust model — read this before auditing someone else's notebook

Auditing code means **running** it, and the capture artifact contains pickled
objects. A pickle produced by hostile code executes code when it is loaded.
So the rule is absolute: **the capture artifact is unpickled only inside a
sandbox**, never in the CLI's own process. Only JSON metrics come back out.

Trust is therefore per mode ([ADR-015](docs/decisions/015-trust-model-per-mode.md)):

- **Local mode (default).** Your notebook runs as a subprocess with a
  timeout. That is a convenience, **not a security boundary** — process-level
  isolation is weak on Windows (no rlimits, no network namespace). The stated
  model is "you are auditing your own code on your own machine, with the same
  trust as running the notebook yourself."
- **`--docker`.** One container per stage: `--network=none`,
  `--cap-drop=ALL`, read-only rootfs, non-root, memory/cpu/pid limits.
  **Required for code you did not write.**

Two more rules that hold in both modes: no traceback from user code or an
unpickled object is ever printed (it is untrusted text — the report says what
failed in one line), and every column name reaching a report is escaped —
HTML through Jinja autoescape plus a `default-src 'none'` CSP, Markdown
through `md_escape`. Tests inject `<script>` and friends.

---

## Reading the code

```
src/app/audit/        the auditor. Imports no database, by CI contract.
  trace/              hooks, the bootstrap, the notebook runner
  reconstruct/        canonical pipeline + fidelity replay
  inspect/            deterministic checks -> Hypothesis
  analysis/           the fixed executor: replay, interventions, describe
  judge/              verdict policy, corrected score
  report/             md / html / json / edml_fixed_pipeline.py
  graph/              LangGraph nodes; NODE_KINDS labels each LLM or DETERMINISTIC
  llm/                token budget, prose-only explanation
src/app/domain/       pure: imports nothing external, enforced in CI
src/app/ml/           profiling, leakage detectors, pure statistics
src/app/sandbox/      the isolation boundary
benchmark/            33 labelled cases, three systems, a pure scorer
```

Twelve `import-linter` contracts hold these boundaries in CI. *A dependency
rule that isn't tested is a comment.*

---

## The platform underneath

Before the pivot this was a full server-side system, and it still works and
still passes its tests: FastAPI + Postgres + Redis + MinIO, a
`SELECT ... FOR UPDATE SKIP LOCKED` job queue with leases and a reaper, a
LangGraph investigation graph that **pauses across processes** for human
approval, argon2id auth with refresh-token reuse detection, Docker-sandboxed
training, an evidence/claims graph, the Skeptic and its verdict policy,
Prometheus + Grafana, and a React frontend. Phases 0–15 in
[`PROGRESS.md`](PROGRESS.md).

It is **deliberately not wired to the auditor yet.** The audit core must not
depend on a database, and the server path is frozen until the decision gate
([ADR-013](docs/decisions/013-audit-the-users-pipeline.md)).

Two things the platform measured, kept here because the project's rule is
that no claim ships without a measurement:

- **Leakage detectors** — recall 1.000, precision 0.857 on a 12-dataset
  labelled suite that is half clean on purpose. CI fails if either drops.
- **Read API under load** — p95 **27 ms** at 100 concurrent users; **collapse
  at 250**, because the 10-connection database pool saturates. This
  *falsified a prediction the project had written down* — ADR-011 said the
  threadpool would bind first, added "including if we turn out to be wrong,"
  and was wrong. Writing the prediction down is what made it findable.
  [`docs/deploy/load-test-results.md`](docs/deploy/load-test-results.md).

---

## Status

**Transition MVP, week 5 of 6.** Built: the five stages, the CLI, the Jupyter
magic, the MCP server, the reference-pipeline generator, the audit graph with
its prose-only LLM node and token budget, a wheel verified in a clean venv on
Windows and a clean `python:3.12-slim` container on Linux, and the 33-case
benchmark. Remaining: the comparison systems' final numbers and the write-up
on public notebooks.

**A decision gate at the end of week 6** decides whether this continues:
*continue if the benchmark beats the frontier-model baseline on confirmed
findings and at least three real public notebooks show a verified inflation.*
Otherwise the reusable core moves to the next idea. The gate is written down
in advance, with its criteria, precisely so that it cannot be argued away
afterwards.

Plan: [`02 transition MVP plan.md`](02%20transition%20MVP%20plan.md).

---

## Documentation

| | |
|---|---|
| [`02 transition MVP plan.md`](02%20transition%20MVP%20plan.md) | **current plan** — the pivot, week by week, gates, benchmark |
| [`PROGRESS.md`](PROGRESS.md) | what was built each session, and what broke |
| [`docs/decisions/`](docs/decisions/) | ADRs 001–020, each with a "revisit when" |
| [`docs/security/threat-model.md`](docs/security/threat-model.md) | trust boundaries, STRIDE, and the test each mitigation names |
| [`docs/architecture/`](docs/architecture/) | HLD, data model, DDL |
| [`docs/learning/`](docs/learning/) | notes written while building |
| [`CONTEXT.md`](CONTEXT.md) | the original specification |
| [`00 scope and plan.md`](00%20scope%20and%20plan.md) | what was cut from it, and why |
| [`01 roadmap.md`](01%20roadmap.md) | the platform's verified gaps — superseded until the gate |

---

## Not built, on purpose

Kubernetes, Kafka, microservices, a service mesh, multi-region, a vector
database, AutoML, a model registry, deep learning, LLM-generated code. Each
was considered and each has a recorded reason. The rule: *what requirement
does this solve today?* — "it might be useful later" is a no.

---

## Licensing note

MIT (see [LICENSE](LICENSE)). The stack is open source with one exception
worth naming rather than glossing: **Redis 7.4+ is RSALv2/SSPL —
source-available, not OSI-approved open source.** [Valkey](https://valkey.io)
(BSD-3) is a drop-in replacement, and `redis:8-alpine` is AGPL-3.0.
Everything else — PostgreSQL, MinIO, Prometheus, Grafana, Caddy, Ollama,
scikit-learn, Locust — is OSI open source. Redis is not needed to run an
audit.
