<div align="center">

<pre>
███████╗██████╗ ███╗   ███╗██╗
██╔════╝██╔══██╗████╗ ████║██║
█████╗  ██║  ██║██╔████╔██║██║
██╔══╝  ██║  ██║██║╚██╔╝██║██║
███████╗██████╔╝██║ ╚═╝ ██║███████╗
╚══════╝╚═════╝ ╚═╝     ╚═╝╚══════╝
evidence-driven machine learning
</pre>

### Your model scored 0.85. Should anyone believe it?

**edml reruns your own ML pipeline with each suspected leak removed, and tells you what the score really is.**

[![CI](https://github.com/Manu-Sal-07/Evidence-Based-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/Manu-Sal-07/Evidence-Based-ML/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Sandbox](https://img.shields.io/badge/sandbox-network%3Dnone-critical?logo=docker&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-never%20decides-blueviolet)

[**Quickstart**](#-quickstart) · [**How it works**](#-how-it-works) · [**Proof**](#-proof-not-promises) · [**Security**](#-built-to-run-code-you-did-not-write) · [**Docs**](#-documentation)

</div>

---

```console
$ edml audit cns_nc/ --docker
auditing 01_phanloai/python/doi_chieu_sklearn.py (fits at top level; ...)

Verdict: INFLATED
Claimed 0.852 -> corrected 0.781            # ROC AUC
  [CONFIRMED] DEDUPLICATE_THEN_SPLIT (drop +0.072, 95% CI 0.065–0.079)
  [SUSPECTED] GROUP_SPLIT
```
<sub>Output trimmed, with scores at the precision the case record keeps.</sub>

> That is a real repository from GitHub. Its data held 32,246 rows that were identical in all 35
> columns, so a random split put the same booking in train *and* test (43.9% of validation rows were
> copies). edml didn't just *warn* about it: it deduplicated, **reran the author's own pipeline**,
> and measured the 0.072 the mistake was worth.

---

## ✦ Why edml exists

Every data-validation tool can say *"this might be leakage."* Almost nobody acts on it, because a
static check can't tell a real leak from a strong feature.

edml produces something harder to ignore: **a measured number.** *Your 0.85 is a 0.78, and here is
the experiment that shows it.*

<table>
<tr>
<td width="33%" valign="top">

### 🔬 It measures
Each suspected problem becomes an experiment. The fix is applied, the pipeline is rerun with paired
repeated cross-validation, and the drop comes with a confidence interval.

</td>
<td width="33%" valign="top">

### 🧱 It never rewrites your code
Your pipeline runs once, under hooks. edml captures the real objects and replays them through its
own fixed executor, and it proves the replay matches your score to within 0.005 before trusting it.

</td>
<td width="33%" valign="top">

### ⚖️ No LLM ever decides
Every verdict is a pure, tested Python function of measured findings. A language model is **off by
default**, and with `--llm` it only writes prose.

</td>
</tr>
</table>

---

## ⚡ Quickstart

You need Python 3.12 and Docker. Install into a virtual environment, so edml's pinned packages
don't clash with your other projects.

```sh
git clone https://github.com/Manu-Sal-07/Evidence-Based-ML.git
cd Evidence-Based-ML
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install .                                        # or, much faster: uv pip install .

edml setup                               # builds the two sandbox images locally (one time)
edml audit path/to/notebook.ipynb --docker
edml audit path/to/repository/ --docker  # or a whole repo: edml finds the file that trains
```

<details>
<summary><b>Flags, exit codes and other front ends</b></summary>

<br>

| Flag | What it does |
|---|---|
| `--docker` | run everything in sandboxes. **Use it for any code you didn't write.** |
| `--out DIR` | where the report goes (`edml_report.html`, `.md`, `.json`, `edml_fixed_pipeline.py`) |
| `--json` | print the result as JSON and write no files |
| `--repeats N` | paired repeats per experiment (default 10) |
| `--llm` / `--llm-budget` | add model-written explanations (prose only), under a hard token budget |
| `--no-ask` | never prompt; take the inferred metadata |

**Exit codes, so CI can block a merge:** `0` trustworthy · `1` inflated · `2` unverifiable · `3` audit error

```sh
%load_ext app.audit.magic    # inside Jupyter, then run: %audit
edml-mcp                     # an MCP server exposing audit_pipeline(path) to agents
```

**Using a model (optional).** There is no default provider, so `--llm` with nothing configured
**fails loudly** rather than inventing output. The fully open-source path is
[Ollama](https://ollama.com): `EDML_LLM_PROVIDER=ollama edml audit nb.ipynb --llm`.

</details>

---

## 🧭 How it works

```mermaid
flowchart LR
    A["📓 Your notebook<br/>or repository"] --> T
    subgraph S["🔒 Sandbox · no network · read-only · non-root"]
        T["1 · Trace<br/>run once under hooks"]
        I["4 · Intervene<br/>rerun with each fix"]
    end
    T --> R["2 · Reconstruct<br/>replay must match<br/>your score ±0.005"]
    R --> N["3 · Inspect<br/>deterministic checks<br/>→ hypotheses"]
    N --> I
    I --> J["5 · Judge<br/>pure verdict policy"]
    J --> V{"TRUSTWORTHY<br/>INFLATED<br/>UNVERIFIABLE"}
```

| Stage | What happens |
|---|---|
| **1 · Trace** | Hooks wrap every split, fit, transform, resample and metric call in scikit-learn, imbalanced-learn, XGBoost, LightGBM and CatBoost. Each call is logged with row counts, columns and a data fingerprint. |
| **2 · Reconstruct** | A canonical pipeline is rebuilt from the trace and replayed **unchanged**. If it can't reproduce your score within 0.005, the audit says **UNVERIFIABLE** instead of guessing. |
| **3 · Inspect** | Deterministic checks: transformer fitted before the split, resampling before the split, the same entity in train and test, time order violated, duplicates across the split, a column recorded after the outcome. |
| **4 · Intervene** | Each hypothesis maps to one allow-listed fix, written as a declarative spec and **never generated code**. Every fix is measured with paired repeated CV and an exact paired t-test. |
| **5 · Judge** | A fixed policy marks each finding `CONFIRMED`, `SUSPECTED` or `CLEARED`, then labels the score and computes a corrected estimate. |

**Whole repositories, too.** Point edml at a folder and it follows the imports and function calls to
find the file whose code actually reaches a `.fit`, even when the training happens three function
calls deep inside a package.

---

## 📊 Proof, not promises

### On a labelled benchmark
33 cases (25 with a planted bug, 8 deliberately clean), scored against known true scores:

| | **edml** | Frontier LLM alone | Deepchecks |
|---|:---:|:---:|:---:|
| Finds the planted bug | **93%** | **93%** | 37% |
| Confirmed findings that are real | **100%** | 89% | 31% |
| False alarms on clean cases | **0 / 8** | **0 / 8** | 7 / 8 |
| Median error of the corrected score | **0.017** | 0.139 | no estimate |

edml's corrected score is **8× closer to the truth** than a frontier model reading the same
notebook. The model does confirm more bugs, though: it spots columns recorded after the outcome,
which edml leaves as `SUSPECTED`. Deepchecks is a data-validation suite rather than a pipeline
auditor, so most of these bugs are outside what it was built to see.
[Full results](docs/benchmark/results.md)

### In the wild

| Source | What edml verified |
|---|---|
| 🏨 GitHub · hotel bookings | **0.852 → 0.781**: duplicate bookings across a random split |
| ❤️ GitHub · heart.csv | **1.00 → 0.81**: 1,025 rows, about 302 unique, so 98.5% of test rows were copies |
| 🏆 Kaggle · resampling sample | **3 inflated notebooks**, drops of 0.063, 0.047 and 0.039, each with a CI that excludes zero |
| ✅ Audits marked TRUSTWORTHY | **19 of 19 correct** on hand verification |

<sub>The Kaggle sample was pre-screened for resampling before the split, so it shows edml verifying
real inflation, not how common inflation is. Every sample was pre-registered in an ADR before it was
run. [Kaggle](docs/benchmark/kaggle-smote-sample.md) · [GitHub](docs/benchmark/caller-audit.md)</sub>

### Do AI coding agents write leakier ML code?
We checked by scanning and auditing agent-written and human-written GitHub repositories. **They
don't, for textbook leaks:** agent code leaked no more often than recent human code. It did hold
**no runnable pipeline at all far more often (68% vs 51%)**, which makes it harder to audit.
[The study](docs/benchmark/agent-code-scan.md)

---

## 🛡 Built to run code you didn't write

Auditing code means **running** it, and edml's capture files contain pickles, which run code when
loaded. So the rules are strict:

- 🐳 **One container per stage**, with `--network=none`, `--cap-drop=ALL`, a read-only root
  filesystem, a non-root user, and memory, CPU and PID limits.
- 📦 **Captures are unpickled only inside the sandbox**, never in your process. Only JSON comes back.
- 🧾 **No traceback from your code is ever printed** (it's untrusted text), and every column name in a
  report is escaped. Tests inject `<script>` and check.
- 📋 Every threat and its test: [`threat-model.md`](docs/security/threat-model.md).

> Without `--docker`, the notebook runs as a local subprocess with a timeout: a convenience for your
> own code, **not** a security boundary.

---

## 🧠 The rule the whole system follows

```
The LLM proposes, reasons and explains.
Deterministic code calculates, validates and decides.
Security code enforces.  Sandboxes constrain.
Humans approve.  The Skeptic challenges.  Evidence supports.
```

Twelve `import-linter` contracts enforce the architecture in CI, because *a dependency rule that
isn't tested is just a comment.*

<details>
<summary><b>🏗 What's inside the repository</b></summary>

<br>

```
src/app/audit/      the auditor (by CI contract, it imports no database)
  trace/            hooks, the notebook and script runners, the sandbox entry point
  reconstruct/      canonical pipeline + fidelity replay
  inspect/          deterministic checks → hypotheses
  analysis/         the fixed executor: replay and interventions
  judge/            verdict policy and corrected score
  report/           HTML / Markdown / JSON / a fixed reference pipeline
  entry_points.py   finds the file that trains, in a whole repository
src/app/domain/     pure domain model, with no external imports (enforced)
src/app/sandbox/    the isolation boundary
benchmark/          33 labelled cases, three systems, a pure scorer
```

**The platform underneath.** Before edml, this was a full server-side system, and it still passes
its tests: FastAPI, Postgres, a `SELECT … FOR UPDATE SKIP LOCKED` job queue with leases, a
LangGraph investigation graph that pauses across processes for human approval, argon2id auth with
refresh-token reuse detection, Docker-sandboxed training, Prometheus and Grafana, and a React
frontend. Under load it held p95 **27 ms** at 100 users and collapsed at 250 on the database pool,
which **falsified the project's own written prediction**. See [`PROGRESS.md`](PROGRESS.md).

</details>

---

## 🗺 Status

| | |
|---|---|
| ✅ | The audit engine, the CLI, the Jupyter magic and the MCP server |
| ✅ | Whole-repository audits that follow the caller to the code that trains |
| ✅ | `edml setup`: builds the sandbox images on your machine and publishes nothing |
| ✅ | Measured against a frontier LLM and Deepchecks; validated on Kaggle and GitHub |
| 🔜 | A fast duplicate-row pre-check · a PyPI release |

What's next and what's set aside: [`docs/backlog.md`](docs/backlog.md).

---

## 📚 Documentation

| | |
|---|---|
| [`docs/decisions/`](docs/decisions/) | 36 architecture decision records, each with its reason and a "revisit when" |
| [`docs/benchmark/`](docs/benchmark/) | every measurement, alongside the ADR that pre-registered it |
| [`docs/security/threat-model.md`](docs/security/threat-model.md) | trust boundaries, STRIDE, and the test that covers each mitigation |
| [`docs/architecture/`](docs/architecture/) | the high-level design, data model and DDL |
| [`PROGRESS.md`](PROGRESS.md) | what was built each session, and what broke |

**Not built, on purpose:** Kubernetes, Kafka, microservices, a vector database, AutoML, a model
registry, LLM-generated code. Each was considered, and each has a recorded reason.

---

## 📄 License

edml is released under the **[MIT License](LICENSE)**. © 2026 Manohara Sal.

<table>
<tr>
<td width="50%" valign="top">

**✅ You can**
- use it, privately or commercially
- copy it, change it and build on it
- share it or sell what you build with it

</td>
<td width="50%" valign="top">

**📌 You must**
- keep the copyright and license notice in copies of the code

**⚠️ No warranty**: it comes as-is, and the authors aren't liable for what it does.

</td>
</tr>
</table>

<sub>This is a summary for convenience. The [LICENSE](LICENSE) file is the actual terms.
On dependencies: Redis 7.4+ is source-available, not OSI open source. An audit doesn't need it,
and [Valkey](https://valkey.io) is a drop-in replacement.</sub>

---

<div align="center">

<sub>Built to answer one question honestly: <i>should this ML result be trusted?</i></sub>

</div>
