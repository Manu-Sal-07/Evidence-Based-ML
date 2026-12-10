# Evidence-Driven ML — Transition MVP Plan

Nov 22, 2026 · Live version: https://claude.ai/artifact/4W3n4uECQQqZ6L1RtcLEWL

## Summary

In 6 weeks (about 130 hours), turn evidence-driven-ml from "upload a CSV and we train our own models" into **"run `edml audit your_notebook.ipynb` and learn whether your claimed score is real, with proof."** The tool runs the user's own pipeline, captures how it trained and evaluated, reruns it with each suspected problem fixed, and reports the measured score change for each one.

**The one sentence:** other tools flag possible leakage; this one proves it by rerunning your pipeline with the leak removed and measuring the drop.

**Definition of done for the MVP:**

1. `pip install edml` then `edml audit notebook.ipynb` works on Windows and Linux, in the user's own Python environment, with no Docker, Postgres or Redis.
2. On the 6 golden fixture notebooks, every planted bug is CONFIRMED with a measured drop, the clean notebook comes back TRUSTWORTHY, and the corrected score lands within 0.02 of the known true value.
3. A benchmark of at least 30 labelled cases shows the tool against a frontier model alone and against Deepchecks.
4. A write-up of results on 20–30 public notebooks has been published.

**Decision gate at the end of week 6:** ~~continue if the benchmark beats the frontier-model baseline on confirmed findings and at least 3 real notebooks show a verified inflation.~~ **Amended 2026-12-09 by [ADR-021](docs/decisions/021-the-gate-criterion-named-the-wrong-quantity.md), after the baseline ran and tied on confirmed findings (0.926 vs 0.926).** The original clause named detection, which this project does not claim; it now names corrected-score accuracy, which it does. **Amended again 2026-12-09** once the baseline's spread was measured over 3 runs: it scored confirmed recall 0.9259, 0.9259 and **1.0000**, so it matched edml twice and beat it once. Detection is therefore **withdrawn from the gate entirely** rather than relaxed. Continue if (1) edml's median correction error is at least 5x lower than the baseline's **best** observed run (measured 16.4x), (2) edml's median correction bias is within +/-0.02 while the baseline's share of estimates above the true score is >= 0.90 in every run (measured +0.0010; baseline 1.0000 in all three runs, 75 estimates of 75), and (3) at least 3 real notebooks show a verified inflation. **Decided 2026-12-10 by [ADR-023](docs/decisions/023-week-6-gate-failed-reuse-the-core.md): clause 3 is unmet after 12 real notebooks were actually run (0 CONFIRMED), so the gate fails.** Clauses 1 and 2 passed; the conjunction did not. Per ADR-013's stated consequence, the reusable core (sandbox, intervention engine, evidence graph) moves to the next idea -- which idea is not decided by that ADR.

**Frozen for these 6 weeks:** OpenTelemetry, the object sweeper, ToolGateway, load testing, and any new server-side feature. The existing platform keeps working and is wired to the new audit core only after the gate.

## Architecture

The design is **capture and reconstruct**. The user's code runs once under hooks that record what it fitted, how it split and how it scored. Every intervention after that runs on the captured objects through **our own fixed executor**. We never rewrite user code. This is what keeps the system reliable and keeps ADR-003 ("an LLM never writes code") true.

```
User code runs once; every rerun uses our fixed executor

 Entry points                          LLM, optional
 CLI · Jupyter · MCP · server later    metadata · post-outcome suspicion · narration · never decides
        |                                       :                          :
        v                                       :                          :
 [1 Trace]*  -->  [2 Reconstruct]  -->  [3 Inspect]  -->  [4 Intervene]*  -->  [5 Judge]
 user code,       canonical form        code, data,       allow-list only      verdict policy
 once; hooks      fidelity replay       eval checks       5x5 repeated CV      corrected score
 log calls                              -> hypotheses
        |                                                                          |
        v (traces and runs)                                                        v
 Evidence store                                            Outputs
 JSON file (CLI) · Postgres (server)                       report · JSON + exit code · edml_fixed_pipeline.py

 * = runs in a sandbox; capture artifacts are unpickled only here
```

Only stages 1 and 4 touch user code or user objects, and both run in a sandbox. The LLM feeds the inspect and judge stages but never decides a verdict.

### Why not rewrite the user's code?

Rewriting arbitrary notebook code (moving a scaler, changing a split) with AST edits or an LLM breaks on the first unusual notebook, and an LLM-written rewrite can't be trusted to change only one thing. Capturing objects at runtime instead works on any code that calls the sklearn-compatible API, whatever the code looks like.

### The five stages

1. **Trace (user code, once).** Execute the notebook or script with hooks injected through a bootstrap module. Hooks wrap `train_test_split`, CV splitters and `cross_val_score`/`cross_validate`, search CVs, every estimator's `fit`/`fit_transform`/`transform`/`predict`/`predict_proba` (all classes from `sklearn.utils.all_estimators()`, plus the xgboost and lightgbm sklearn wrappers), imblearn's `fit_resample`, and the sklearn metric functions. Each call is logged as an event with the object's identity, row count, column names and a fingerprint of the data. Output: a `PipelineTrace` (JSON) plus a capture artifact (pickled clones and the raw frame).
2. **Reconstruct and check fidelity.** Build a canonical pipeline from the trace: the raw feature frame at its first fit, the target, the ordered pre-split transformers, the final estimator, the split description and the metric. Then **replay it unchanged**. If the replay doesn't reproduce the claimed score within 0.005, structural interventions are marked UNVERIFIABLE instead of guessing. The report always states how much of the pipeline was reconstructed.
3. **Inspect.** Deterministic checks on the trace and the captured frames (code, data and evaluation checks; Scope lists them), plus an optional LLM pass for post-outcome column names. Each check emits a `Hypothesis` tied to an allow-listed intervention.
4. **Intervene.** Each hypothesis becomes an `InterventionSpec`, a declarative document like today's `PlanSpec`: move transformers into folds, move resampling into folds, group split, time split, drop a column, label permutation, adversarial validation. Runs use repeated CV (5 × 5 folds, paired seeds) so each change gets a confidence interval from your existing `significance.py`.
5. **Judge and report.** A deterministic policy (an extension of the current verdict policy) labels each finding CONFIRMED, SUSPECTED or CLEARED, labels the claimed score TRUSTWORTHY, INFLATED or UNVERIFIABLE, and computes a corrected estimate by applying confirmed fixes in a fixed order. The LLM only writes the explanation.

### Checked against the current codebase

| Existing piece | Fits? | What changes |
| --- | --- | --- |
| `sandbox/runner.py` + `domain/sandbox.py` (typed requests, result file, exit codes) | Yes | Add `TraceRequest` and `InterventionRequest` types. The runner already treats its contents as hostile, which is exactly right for user code. |
| Sandbox image (fixed dependencies) | Partly | Server mode can only run notebooks whose imports are in the image; it fails with a clear "unsupported import" message. Local mode uses the user's own environment, so there is no dependency problem. |
| `domain/plan_spec.py` (declarative, `extra="forbid"`) | Yes | `InterventionSpec` follows the same pattern. The LLM can only pick from an allow-list. |
| `ml/leakage.py` detectors | Yes | Run on the captured raw frame instead of an uploaded CSV. |
| `domain/skeptic.py` check registry + verdict policy | Yes | New checks plug in through the same `SkepticCheck` interface. The verdict policy gains CONFIRMED/SUSPECTED/CLEARED. |
| `domain/significance.py` | Yes | Used for intervention deltas. |
| Evidence and claims graph | Yes | Claim = "the claimed score is trustworthy"; evidence = intervention runs. |
| Repositories (SQLAlchemy, Postgres migrations) | No, for the CLI | The audit core must not depend on a database. It returns an `AuditResult`. A JSON file adapter serves the CLI; the Postgres adapter is wired in after the gate. |
| LangGraph + Postgres checkpointer | Partly | The CLI uses LangGraph's in-memory checkpointer. The server keeps Postgres. |

### Two problems found while checking, and their fixes

- **Unpickling user objects outside the sandbox would be remote code execution.** A pickle produced by hostile code runs code when loaded. Rule: **the capture artifact is only ever unpickled inside a sandbox.** Intervention runs mount it read-only in a fresh sandbox, and only JSON metrics come out. The worker and CLI parent process never call `pickle.load`. This needs a test and an ADR.
- **Process-level isolation is weak on Windows** (no rlimits, no network namespace). Local mode therefore runs as a plain subprocess with a timeout, under a stated trust model: "you are auditing your own code on your own machine, with the same trust as running the notebook yourself." Docker isolation is required for server mode and for anyone auditing code they didn't write.

## Scope

The MVP audits **tabular, supervised pipelines built on the sklearn API**: pandas plus scikit-learn, xgboost and lightgbm (sklearn wrappers), and imbalanced-learn. Binary classification and regression come first; multiclass reuses the same code.

### Inputs

- A `.ipynb` notebook or a `.py` script, run as a whole from top to bottom
- The data files it loads, read from the user's disk in local mode
- Metadata it infers and asks the user to confirm: target, task type, entity ID column, time column, claimed score
- Optional `edml.yaml`: skip checks, set time and cost budgets, choose the LLM provider

### Checks in the MVP

| Group | Check | Intervention that verifies it |
| --- | --- | --- |
| Code | Transformer fitted on all rows before the split | Move the transformers inside the CV folds |
| Code | Resampling (SMOTE and similar) before the split | Move resampling inside the folds |
| Code | Feature selection fitted before the split | Move it inside the folds |
| Code | Hyperparameter search scored on the test set | Nested CV estimate |
| Data | Target copy or re-encoding (existing detector) | Drop the column |
| Data | Identifier column (existing detector) | Drop the column |
| Data | Strong single-feature association (existing detector) | Drop the column |
| Data | Post-outcome column (LLM suspects it from the name and sample values) | Drop the column |
| Data | Same entity in train and test | Group split by entity ID |
| Data | Time ordering violated (existing detector, plus test rows dated before train rows) | Time-based split |
| Data | Exact or near-duplicate rows across train and test | Deduplicate, then split |
| Eval | Score unstable across seeds | Repeated CV distribution |
| Eval | Metric misleading for class balance (existing check) | Report the right metric alongside |
| Eval | No baseline (existing check) | Majority or mean baseline run |
| Any | Hidden leak of any kind | Label permutation test |
| Any | Train and test drawn from different distributions | Adversarial validation |

**Honest limit:** feature engineering written in plain pandas before the first sklearn fit (for example a rolling mean over the whole dataset) is baked into the captured frame, so its structure can't be intervened on. Those findings come from data checks and LLM reading of the code, and stay **SUSPECTED** unless a data-level intervention confirms them.

### Outputs

- A terminal summary with the verdict, corrected score and top findings
- `edml_report.html` and `.md`, each finding with its evidence chain (claim, intervention, measured change with confidence interval)
- `edml_result.json` and an exit code: 0 = trustworthy, 1 = inflated, 2 = unverifiable, 3 = audit error. CI can block on 1.
- `edml_fixed_pipeline.py`: a clean reference pipeline **generated from templates by deterministic code**, not by an LLM

### Not in the MVP

Deep learning, NLP, images, RAG and agent evaluation (the plugin layout leaves room for them), Spark-scale data, auto-patching the user's own notebook, the GitHub Action, and wiring the audit into the web platform. These are listed under Week 6 as next steps.

### Trust model

| Mode | Where user code runs | Isolation | Who it's for |
| --- | --- | --- | --- |
| Local CLI, Jupyter, MCP | User's machine, user's environment | Subprocess with a timeout | Auditing your own code |
| Local CLI with `--docker` | Your existing sandbox image | Container: no network, read-only filesystem, limits | Code you didn't write |
| Server (after the gate) | Your existing worker plus sandbox | Container, as today | Teams |

## Week-by-week plan

The riskiest part, tracing arbitrary notebooks, comes first, so a dead end shows up in week 1 and not in week 5. Every week ends with an exit check you can run; if it fails, the next week's scope shrinks, not the deadline. Hours assume about 22 a week.

```
Three gates decide whether each phase is really done

Phase A · Core engine (weeks 0–3)
  o Week 0 · Freeze, ADRs, failing test          6 fixture notebooks with known true scores
  o Week 1 · Trace runner                         hooks and nbclient; local and Docker runners
  o Week 2 · Reconstruct and inspect              fidelity replay within 0.005; structural and data checks
  o Week 3 · Intervention engine and verdict      repeated CV, confidence intervals, unpickle only in sandbox
  ◇ Gate · Golden test green                      every planted bug CONFIRMED; corrected score within 0.02
Phase B · Usable product (week 4)
  o Week 4 · CLI, report, LLM nodes, packaging    edml audit, HTML report, LangGraph, Jupyter magic
  ◇ Gate · Clean install works                    pip install and audit in under 5 minutes on Windows and Linux
Phase C · Proof (weeks 5–6)
  o Week 5 · Benchmark and MCP                    30+ cases against a frontier model and Deepchecks
  o Week 6 · Real notebooks and write-up          20–30 public notebooks, verified findings, outreach
  ◆ Decision gate · Continue, or reuse the core   beats the frontier model on precision and correction error; 3+ real inflations
```

A phase is done only when its gate passes; scope shrinks if a gate slips.

### Week 0 (3–4 days, ~10 h): freeze, decide, write the failing test

- [x] Freeze all infrastructure work; add a "Frozen" note to `01 roadmap.md`
- [x] ADR-013: the pivot from "train on an uploaded CSV" to "audit the user's pipeline"
- [x] ADR-014: capture and reconstruct, never rewrite user code
- [x] ADR-015: trust model per mode, and the rule that capture artifacts are unpickled only inside a sandbox
- [x] ADR-003 amendment: user code now runs, but only in the trace run; LLM output still never runs as code
- [x] Create `src/app/audit/` (core library, no database imports) and add an import-linter contract that enforces it
- [x] Write 6 golden fixture notebooks with known true scores: clean, scaler before split, SMOTE before split, same customer in train and test, time leak, post-outcome column
- [x] Write `tests/acceptance/test_audit_golden.py`. It stays red until week 3.

**Exit:** ADRs merged, fixtures run by hand and give the expected leaky scores, acceptance test exists and fails.

### Week 1 (~22 h): trace runner

- [x] Bootstrap module that installs hooks before user code imports sklearn
- [x] Hooks for splitters, CV helpers, search CVs, estimator methods, `fit_resample`, metric functions
- [x] Event log: sequence number, call, class, object identity, rows, columns, data fingerprint (hash of a fixed row sample plus shape)
- [x] Notebook execution through `nbclient`, with `MPLBACKEND=Agg`, cell timeouts and a total time budget
- [x] `TraceRequest` in the sandbox protocol; local subprocess runner and Docker runner behind one `TraceRunner` port
- [x] Seed-stability rerun: execute 3 times with different seeds where the notebook allows it

**Exit:** all 6 fixtures produce a `PipelineTrace` in both runners, and the claimed score is identified automatically in at least 5 of 6.

### Week 2 (~22 h): reconstruct, fidelity check, inspect

- [x] Canonical pipeline builder from the trace, using `sklearn.clone` for unfitted copies
- [x] Fidelity replay with a 0.005 tolerance; coverage report saying what was and wasn't reconstructed
- [x] Structural checks: fit before split, resample before split, selection before split, search scored on test
- [x] Data checks on the captured raw frame: existing four detectors plus entity overlap, cross-split duplicates, test rows dated before train rows
- [x] Metadata inference (target, entity ID, time column) with a confirmation prompt in the CLI

**Exit:** all 6 fixtures reconstruct within tolerance and each planted bug produces the right hypothesis with no false hypothesis on the clean fixture.

### Week 3 (~22 h): intervention engine and verdict

- [x] `InterventionSpec` schema in the style of `plan_spec.py`, with `extra="forbid"` and an allow-list
- [~] Intervention executor. **Corrected 2026-12-10, found while chasing a real notebook's blocked finding:** `graph/build.py`'s `TESTABLE` set only runs six of the twelve `InterventionKind`s -- into-folds (both), drop column, group split, time split, dedupe. **`NESTED_CV`, `REPEATED_CV`, `BASELINE_RUN`, `RIGHT_METRIC`, `LABEL_PERMUTATION` and `ADVERSARIAL_VALIDATION` have no executor at all**, so a hypothesis of those six kinds would report `_untested("this intervention is not supported yet")` rather than CONFIRMED or SUSPECTED. The six golden fixtures never caught this: they exercise five of the six implemented kinds and none of the six missing ones, so the Phase A gate passed without ever running them. **Second correction, same day, after reading further:** only `NESTED_CV` is actually reachable -- `inspect/structural.py` is the only place any `Hypothesis` is constructed, and it only ever emits `MOVE_TRANSFORMERS_INTO_FOLDS`, `MOVE_RESAMPLING_INTO_FOLDS` and `NESTED_CV` (the other two already have executors). `REPEATED_CV`, `BASELINE_RUN`, `RIGHT_METRIC`, `LABEL_PERMUTATION` and `ADVERSARIAL_VALIDATION` are allow-listed and rendered in `report/render.py`'s switch but **no check in the codebase ever proposes one** -- they are unbuilt future checks, not live findings stuck untested, and building executors for them now would be exercising nothing. And the one real `NESTED_CV` case this surfaced (PythonDataScienceHandbook 05.03, claimed 0.8973 from `GridSearchCV.best_score_`) turns out to be weak grounds to build on: reading the notebook past the traced cell shows it is a mechanics demo of `GridSearchCV` with no reported accuracy anywhere in the prose and no real held-out test labels (`y_test` there is prediction output for a plot, not ground truth) -- not a claim the book is making, so "confirming" an inflation on it would not be a real finding either. `reconstruct/plan.py` still correctly refuses to build a plan when the claimed metric is a search's own score, and that refusal is doing its job here, not blocking one. Net conclusion: there is no quick win left in the `InterventionKind` allow-list. The real remaining work is new checks that would ever produce these five hypothesis kinds in the first place -- genuine new feature scope, not a fix, and not attempted this session for that reason.
- [x] Repeated 5 × 5 CV with paired seeds; confidence intervals through `significance.py`
- [x] Interventions run inside a sandbox that loads the capture artifact; only JSON comes out. Add a test that fails if the parent process ever unpickles.
- [x] Verdict policy: CONFIRMED needs a confidence interval excluding zero and a drop of at least 0.01; cumulative corrected estimate with fixes applied in a fixed order (preprocessing, resampling, split, columns)
- [x] Map results onto the evidence and claims model

**Exit:** the golden acceptance test is green. Every planted bug is CONFIRMED, the clean fixture is TRUSTWORTHY, and corrected scores are within 0.02 of the true values. **Caveat added 2026-12-10:** this is true and still passes, but it was never a test of all twelve `InterventionKind`s -- the six fixtures above only exercise the six kinds that have an executor. A green exit here says the implemented path works, not that the full allow-list does.

### Week 4 (~22 h): what the user touches

- [x] `edml audit <path>` CLI (Typer), with `--docker`, `--no-llm`, `--json`, and the exit codes from Scope
- [x] HTML and Markdown report (Jinja templates) showing each finding's evidence chain
- [x] Deterministic reference-pipeline generator for `edml_fixed_pipeline.py`
- [x] LangGraph audit graph with the in-memory checkpointer; interventions fan out with `Send`; interrupt for metadata confirmation
- [~] LLM nodes, each optional. **Partly done (2026-12-10):** narration (`audit/llm/explain.py`, schema-validated, facts-only input) and the per-audit token budget (`audit/llm/budget.py`) are built. **Post-outcome column suspicion and cell labelling are not**, and post-outcome is the one that matters: it is a row in the Checks table with no other detector behind it, so that check currently does not exist.
- [x] Jupyter magic: `%load_ext edml`, then `%audit`
- [x] Package as a wheel; install into a clean venv on Windows and on Linux and run the fixtures

**Exit:** a fresh venv on both platforms runs `pip install` and then audits a fixture in under 5 minutes, with and without an LLM.

### Week 5 (~22 h): prove it

- [x] Benchmark of at least 30 labelled cases (see Benchmark)
- [x] Baseline 1: a frontier model given the notebook and a strong prompt. Baseline 2: Deepchecks' train-test validation suite on the captured splits.
- [x] Scoring script plus a CI job that fails on regression
- [x] MCP server exposing `audit_pipeline(path)` with the official Python SDK, so coding agents can call it

**Exit:** benchmark report committed in the repo with all three systems scored.

### Week 6 (~22 h): real-world run and the gate

- [x] Run on real public notebooks; manually verify every CONFIRMED finding. **12 of 239 discovered notebooks were auditable and all 12 were run (2026-12-10). 0 CONFIRMED, so nothing to verify.** 239 notebooks were discovered from 5 repositories; 203 have no train/test split at all (a genre problem -- EDA notebooks, not modeling ones), and of the 12 that could be run, each stops at UNVERIFIABLE for a checked, specific reason (see ADR-023's table). The shortfall is real, not a sample-size artifact: discovery was widened three times this phase with measured diminishing returns each time.
- [x] Publish the write-up, then message the notebook authors. **Decided not to, per ADR-023**: with 0 CONFIRMED findings across every real notebook tried, there is nothing to publish or tell an author.
- [x] Rewrite the README around the new flow, with a demo GIF
- [x] Decide at the gate (Summary) and write down the decision. **Decided 2026-12-10 in [ADR-023](docs/decisions/023-week-6-gate-failed-reuse-the-core.md): the gate fails.** Clauses 1 (16.4x) and 2 (+0.0010 vs 1.0000) passed; clause 3 did not, after being given a real chance across 12 real notebooks. The reusable core is kept; which product reuses it next is not decided here.

**The gate failed; see [ADR-023](docs/decisions/023-week-6-gate-failed-reuse-the-core.md).** The "after the gate, if continuing" plan below is retained as a record of what was planned, not as live direction.

**After the gate, if continuing:** wire the core into the server as a `run_audit` job, add the GitHub Action, then start the NLP plugin.

**Cut order if behind:** Jupyter magic, then the MCP server, then adversarial validation. Never cut the fidelity check, the benchmark or the real-world run.

## AI topics and where they do real work

Each topic is in the plan because a component needs it, not to fill a list. If an interviewer asks "why is this here?", the answer is in the third column.

| Topic | Component | Why it's needed | Week |
| --- | --- | --- | --- |
| Agent harness | Trace and intervention runners, budgets, retries, checkpoints | User code is untrusted and slow; runs need limits and must resume | 1, 3 |
| Sandboxing | Docker runner, unpickle-only-inside rule | Executing user code and loading its objects is the main security risk | 1, 3 |
| Multi-agent orchestration | LangGraph: inspector, hypothesis, intervention fan-out, judge, reporter | Interventions are independent and run in parallel; metadata needs a human pause | 4 |
| Guardrails | `InterventionSpec` allow-list, schema-validated LLM output, deterministic verdict | An LLM must never decide a verdict or run code | 3, 4 |
| Prompt-injection defence | Notebook text and data passed as delimited data; verdicts can't read LLM text | A comment like "ignore leaks" in a notebook must change nothing | 4 |
| Context engineering | Pipeline graph and trace summary sent instead of raw notebooks | Real notebooks exceed context and contain noise | 4 |
| Human in the loop | Metadata confirmation interrupt | A wrong target or entity column makes every result wrong | 2, 4 |
| Model routing and cost | Small local model (Ollama) for cell labels, strong model for semantic suspicion, `--no-llm` path | Keeps audits cheap and usable offline | 4 |
| Evals and benchmarks | 30+ labelled cases, two baselines, CI regression gate | Answers "can't a frontier model do this?" with a number | 5 |
| MCP | `audit_pipeline` tool | Coding agents writing ML code can verify it themselves | 5 |
| Observability | `agent_runs` metering per node, cost per audit in the report | You already built it; it now reports per audit | 4 |
| Memory | Per-project file of dismissed findings so they aren't repeated | Repeat false alarms kill adoption. Small, add in week 6 only if time allows. | 6 |

## Benchmark and success metrics

The benchmark replaces the 12 self-generated CSVs as the project's main measurement, because those only test the four detectors against the bugs they were written for.

### Cases (at least 30, target 40)

| Source | Count | How it's labelled |
| --- | --- | --- |
| Semi-synthetic: real public datasets (OpenML, UCI, sklearn built-ins) with a known bug inserted into a realistic notebook | 20–25 | Ground truth by construction: the true score comes from the bug-free version |
| Real public notebooks with documented leakage (Kaggle discussions, papers on leakage in published ML) | 8–10 | Labelled by hand, each with its source linked |
| Clean notebooks with no leak | 5+ | Checks the false-alarm rate |

Download the data by hand: the Bash network allowlist may block automatic fetches.

### What gets scored

| Metric | Definition | Target for the gate |
| --- | --- | --- |
| Detection recall | Planted bugs found, as CONFIRMED or SUSPECTED | ≥ 0.85 |
| Confirmed precision | CONFIRMED findings that are real | ≥ 0.90 |
| False alarms on clean notebooks | Clean notebooks with any CONFIRMED finding | ≤ 1 in 5 |
| Correction error | absolute difference between corrected score and true score | median ≤ 0.02 |
| Reconstruction coverage | Notebooks whose fidelity replay passes | ≥ 70% of real notebooks |
| Runtime | Median local audit time | ≤ 5 min |

### Baselines

- **Frontier model alone:** the notebook plus a strong prompt asking it to find leakage and estimate the true score. Scored on the same detection metrics. It can't measure, so its correction error is scored on whatever estimate it gives.
- **Deepchecks:** its train-test validation suite run on the captured train and test frames. Scored on detection only.

The project's claim holds only if it beats the frontier model on confirmed precision and correction error. If it doesn't, that's the finding, and the gate says what to do.

## Risks and mitigations

The biggest risk is that real notebooks are messier than the fixtures and reconstruction fails often. Week 1 and the coverage metric are there to expose that early.

| Risk | Likelihood | What happens | Mitigation |
| --- | --- | --- | --- |
| Real notebooks don't reconstruct (out-of-order cells, custom classes, pandas-only steps) | High | Many audits are UNVERIFIABLE | Fidelity check never guesses; report coverage honestly; data checks and the permutation test still run on the raw frame. Test on 5 real notebooks in week 2, not only fixtures. |
| Hooks miss calls (estimators not in `all_estimators`, wrappers, custom metrics) | Medium | Claimed score or a fit isn't captured | Log unhooked estimator classes; ask the user for the claimed score when none is detected. |
| Object identity breaks across copies (`.copy()`, `.values`, `pd.concat`) | Medium | Wrong lineage, so a wrong "before split" finding | Match on data fingerprints and row counts, not only identity; every structural finding must be CONFIRMED by an intervention before it's reported as fact. |
| Pickling fails for some objects (lambdas, open files, GPU objects) | Medium | Interventions can't load the capture | Fall back to cloning parameters with `get_params`; mark the affected steps UNVERIFIABLE. |
| Unpickling outside a sandbox by mistake | Low, but severe | Remote code execution | Single loader inside the runner; a test that patches `pickle.load` in the parent and fails if called. |
| Interventions are slow (25 fits per intervention) | Medium | Audits take too long | Parallel processes, subsample above 200k rows (said in the report), fewer repeats with `--fast`. |
| Order of fixes changes each one's measured drop | Certain | Per-finding drops depend on the order | Fixed, documented order; report both the individual and the cumulative drop. |
| LLM flags innocent columns as post-outcome | Medium | False alarms | An LLM suspicion is only SUSPECTED until a drop-column run confirms it. |
| Scope creep back to infrastructure or new modalities | High (it's happened before) | MVP slips | Freeze list in the Summary; anything new goes to after the gate. |
| Benchmark shows no advantage over a frontier model | Possible | The main claim fails | That's the gate's purpose: reuse the sandbox, intervention engine and evidence graph for the next idea. |
