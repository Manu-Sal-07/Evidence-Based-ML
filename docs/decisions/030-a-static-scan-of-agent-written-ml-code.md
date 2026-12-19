# ADR-030: A static scan of agent-written ML code on GitHub, against human-written code

**Status:** Accepted · 2026-12-19 · Pre-registered: written and committed before any GitHub search
was run. Results are appended to `docs/benchmark/agent-code-scan.md` only after the scan.
**Result (2026-12-20):** no agent excess. Hand-verified, 4/300 agent files vs 3/300 recent human
files fit a transformer before the split; 0 vs 0 resample before it. See
[agent-code-scan.md](../benchmark/agent-code-scan.md).

## Context

The project's founding assumption was about **coding agents**: asked for a good score, they chase
the metric rather than understand the data, the pipeline and the model. Every notebook audited so
far (ADR-023, the Kaggle pilot, ADR-026, ADR-029) was written by a person, so that assumption has
never been tested. ADR-029 found the one leak it screened for in 1 of 269 recent human notebooks,
which says something about human practice and nothing about agents.

Sri, 2026-12-19: test real repositories committed by agents, not pipelines an LLM is asked to
write with errors in them. Asking a model to plant errors would only show that edml finds errors
someone planted.

## Decision

Before any agent experiment and before any execution, **read** real code and count known leak
patterns, in three groups selected the same way. Nothing is run; this is a prevalence estimate
from source text, with its precision measured by hand.

### Groups

| Group | Commits | Window (committer date) |
| --- | --- | --- |
| **A. Agent-marked** | message contains one of the agent markers below | 2025-06-01 → 2026-12-19 |
| **B. Recent, unmarked** | same keywords, none of the markers | 2025-06-01 → 2026-12-19 |
| **C. Pre-ChatGPT** | same keywords | 2019-01-01 → 2022-10-31 |

Two reference groups need no GitHub search: ADR-026's sample-2 notebooks (older Kaggle) and
ADR-029's sample-3 notebooks (recent Kaggle), scanned with the same rules.

**Agent markers** (case-insensitive, in the commit message): `Co-Authored-By: Claude`,
`Generated with [Claude Code]`, `Co-authored-by: Copilot`, `copilot-swe-agent`,
`Co-authored-by: Cursor`, `aider:`, `devin-ai-integration`, `openhands`, `Co-authored-by: Codex`.
Hits are counted per marker; a marker that finds nothing is reported as zero.

**Keywords**, the same for every group (one search per keyword, results unioned): `model`,
`train`, `classifier`, `notebook`, `pipeline`, `predict`.

**Selection:** GitHub's commit search, sorted by committer date, newest first. From each commit,
files with status **added** (written in that commit, the strongest attribution available) ending
in `.py` or `.ipynb`, outside `venv`, `site-packages` and test paths. Each file is read at that
commit. At most 3 files per repository, so one repository cannot dominate. Collect until 300
qualifying files per group or the searches are exhausted.

**Qualifying ("an ML pipeline"):** imports scikit-learn, XGBoost, LightGBM or CatBoost, calls
`.fit(`, and calls a supervised metric (the `SUPERVISED_METRIC` list in `realworld/discover.py`).

### Patterns (static, on code with comments removed, in order of appearance)

Leaks:

1. **RESAMPLE_BEFORE_SPLIT** — `.fit_resample(` before the first split call.
2. **SUPERVISED_STEP_BEFORE_SPLIT** — a feature selector or target encoder (`SelectKBest`,
   `SelectPercentile`, `RFE`, `RFECV`, `SelectFromModel`, `TargetEncoder`) and a `.fit(` or
   `.fit_transform(` call both before the first split.
3. **UNSUPERVISED_STEP_BEFORE_SPLIT** — a scaler, imputer, encoder or PCA and a `.fit_transform(`
   call both before the first split. Usually a small effect; reported separately for that reason.
4. **TEST_SET_IN_TRAINING** — the test partition passed to training: `eval_set` or
   `validation_data` containing a name with `test`, or a search's `.fit(` on a `test` name.
5. **NO_HOLDOUT** — a supervised metric is computed but no split or cross-validation call exists.

Practices (for context, not leaks): a scikit-learn `Pipeline`/`make_pipeline`, an imbalanced-learn
pipeline, cross-validation, `stratify=`, `TimeSeriesSplit`, a group splitter.

The first split call is the earliest `train_test_split(`, `cross_val_score(`, `cross_validate(`,
or `.split(` that is not a string's `.split`.

### Measuring the scanner itself

A regex reads text, not meaning. For each leak pattern, **20 flagged files drawn at random**
(pooled across groups, with the group hidden while reading) are checked by hand, and the pattern's
precision is reported beside its rate. A pattern whose precision is below 0.7 is reported but not
interpreted.

### Analysis

Per group: the share of qualifying files with each pattern, with a 95% Wilson interval. The
comparison that matters is **A vs B** (same period, so era is roughly held fixed); **A vs C**
mixes "agent" with "four years of changing practice" and is reported as such.

## Consequences

- What this can show: whether agent-marked ML code on GitHub carries these patterns more often,
  less often, or about as often as human code, within the scanner's measured precision.
- What it cannot show: that a flagged file's score is inflated (only an audit measures that), how
  much code is agent-written without a marker (group B certainly contains some, which pulls A and
  B together), or anything about leaks these patterns cannot see (duplicates, time order,
  post-outcome columns).
- Code is read locally and never committed; results record repository, commit and path, so the
  sample can be re-pulled.
- If group A shows a clear excess of a pattern, the agent experiment (plain prompts, real datasets
  with natural traps, full edml audits) is designed around it. If not, that is reported as plainly.

## Amendment 2026-12-19, before any search: what counts as the first split

Writing the scanner's tests showed the rule above was wrong in two places, both fixed before
any GitHub search ran:

- **`.split(` counts only on a splitter-like receiver** (`kf`, `skf`, `cv`, or a name containing
  `fold` or `split`), not on "any `.split(` that is not a string's". The string exclusion
  missed `'a,b'.split(',')`, so a string split early in a file became "the split" and hid what
  came before the real one. Sample 2's pre-screen had the same flaw.
- **NO_HOLDOUT looks for split and cross-validation calls, not names.** Matching names counted
  `from sklearn.model_selection import train_test_split` as a holdout, so the pattern could
  never fire in a file that imported the function and did not use it.

Both are covered by `tests/realworld/test_leak_patterns.py`.

## Amendment 2026-12-19, after the first collection attempt and before any result: keywords

The first run made about 145 commit lookups in group A and collected **zero** qualifying files.
A probe of 40 group-A commits per keyword, printing counts only (no leak or practice result
was looked at), showed why. Generic words match mostly non-ML work, such as dbt "models" and
app data models; library names match ML code:

| Keyword | Commits | Added `.py`/`.ipynb` | Qualifying |
|---|---|---|---|
| `model` | 40 | 10 | 0 |
| `classifier` | 40 | 22 | 0 |
| `sklearn` | 40 | 59 | 9 |
| `scikit-learn` | 40 | 50 | 3 |
| `xgboost` | 40 | 171 | 22 |

The keywords become, for every group: `sklearn`, `scikit-learn`, `xgboost`, `lightgbm`,
`catboost`, `smote`, `train_test_split`, `random forest`. Everything else stays as above.

**Cost of the change:** the sample is now commits whose message names a library, which leans
toward people who describe their changes, and `smote` leans toward imbalanced problems, the
setting of RESAMPLE_BEFORE_SPLIT. Both biases apply to all three groups alike, so the A-vs-B
comparison stays like-for-like. Absolute rates are a property of this sample, not of GitHub.
