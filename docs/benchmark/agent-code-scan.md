# Agent-written ML code on GitHub vs human code: a static scan (ADR-030)

**Status:** pre-registered 2026-12-19 in
[ADR-030](../decisions/030-a-static-scan-of-agent-written-ml-code.md) (`2ac644b`), with two
amendments committed before any result was seen: the first-split rule (`2ac644b`) and the search
keywords (`b196011`). Collected 2026-12-19/20 with `realworld/agent_scan.py` at `7029464`.

**Headline:** on the textbook leaks a static scan can see, agent-marked ML code is **no worse than
recent human code**: hand-verified, 4 of 300 files vs 3 of 300 fit a transformer on every row
before splitting or cross-validating, 0 vs 0 resample before the split, and 1 vs 1 early-stop on
the test set. Pre-ChatGPT code (2019–2022) carries all three more often. **Era matters more
than authorship.** The founding assumption, that agents chase the metric and skip the basics, is
**not supported for these leaks**. This says nothing about the leaks a static scan cannot see.

The raw scanner output said the opposite (4.0% vs 1.0%, Fisher p = 0.033). That headline would
have been false. The scanner misread agent-style code, and only the hand check showed it. See
"The trap" below.

---

## Collection

| Group | Definition | Qualifying files used | Distinct repos | Notebooks | Added files read |
| --- | --- | --- | --- | --- | --- |
| **A** agent-marked | commit message carries an agent marker; 2025-06-01 → 2026-12-19 | 300 | 220 | 55 | 5,831 |
| **B** recent, unmarked | same window and keywords, no marker | 300 | 225 | 120 | 2,477 |
| **C** pre-ChatGPT | 2019-01-01 → 2022-10-31 | 300 | 219 | 224 | 919 |

- B and C overshot to 301 and 302, because the stop check runs once per commit. The first 300 of
  each are used.
- **Markers in A:** `Co-Authored-By: Claude` 200, `Co-authored-by: Copilot` 59,
  `Co-authored-by: Cursor` 39, `Generated with [Claude Code]` 2. The other five markers found
  nothing. Group A is mostly Claude Code.

## Precision (blind, as pre-registered)

The sample was up to 20 random flagged files per pattern, pooled across groups, with the group
sealed in a separate key while I read them. Judgments were saved before the key was opened.

**Standard used.** A flag is correct only if the leak really happens in the code as it runs:
- **Transformers:** the step is fitted on rows that are later evaluated on, and its output flows
  into the split or cross-validation. A transformer that learns nothing from the data, like
  `PolynomialFeatures`, does not count.
- **TEST_SET_IN_TRAINING:** the set the final score is reported on changes the fitted model,
  through early stopping or best-iteration selection. Monitoring alone does not count.

| Pattern | Correct / checked | Precision | Interpreted? (≥ 0.7) |
| --- | --- | --- | --- |
| RESAMPLE_BEFORE_SPLIT | 10 / 11 (all flags) | 0.91 | yes |
| UNSUPERVISED_STEP_BEFORE_SPLIT | 15 / 20 | 0.75 | yes, but see below |
| SUPERVISED_STEP_BEFORE_SPLIT | 1 / 2 (all flags) | 0.50 | no |
| TEST_SET_IN_TRAINING | 10 / 20 | 0.50 | no |
| NO_HOLDOUT | 3 / 20 | 0.15 | no |

Why each failure happens:
- **NO_HOLDOUT** misses hand-made holdouts: date or year cutoffs, boolean masks, split columns,
  separate test files and custom splitters. It also catches library code and test harnesses.
- **TEST_SET_IN_TRAINING** catches `eval_set` and `validation_data` used only for monitoring.
- **SUPERVISED** read file order rather than run order. In the false case, an RFE inside a
  function above the split runs only on the training split.

## Results

The 95% intervals are Wilson intervals. The rows labelled hand-verified count only flags I
checked by hand, and they are the numbers to quote.

| Pattern | A (agent) | B (recent human) | C (pre-ChatGPT) |
| --- | --- | --- | --- |
| RESAMPLE_BEFORE_SPLIT, raw | 0 (0.0%, [0.0, 1.3]) | 0 (0.0%, [0.0, 1.3]) | 11 (3.7%, [2.1, 6.4]) |
| UNSUPERVISED_STEP, raw | 12 (4.0%, [2.3, 6.9]) | 3 (1.0%, [0.3, 2.9]) | 25 (8.3%, [5.7, 12.0]) |
| **UNSUPERVISED_STEP, hand-verified** | **4 of 12 flags (1.3%)** | **3 of 3 (1.0%)** | 14 of 15 checked |
| TEST_SET_IN_TRAINING, hand-verified (not interpreted) | 1 of 2 | 1 of 2 | 8 of 16 checked, of 17 |
| NO_HOLDOUT, raw (not interpreted) | 116 (38.7%) | 99 (33.0%) | 64 (21.3%) |

**Practices** (the regexes have not been hand-checked; read these as indicative):

| Practice | A | B | C |
| --- | --- | --- | --- |
| `Pipeline` | 31.7% | 41.7% | 10.3% |
| `stratify=` | 28.7% | 32.0% | 8.0% |
| cross-validation | 33.7% | 31.3% | 35.3% |
| group-aware split | 6.3% | 8.0% | 0.3% |
| time-series split | 3.3% | 1.3% | 0.7% |

For reference, the same scanner on Kaggle notebooks, also not hand-checked:

| Pattern / practice | Older Kaggle (149 qualifying) | Recent Kaggle, ADR-029 (225 qualifying) |
| --- | --- | --- |
| Resampling before the split | 12.1% | 0.4% |
| Unsupervised step before the split | 35.6% | 7.6% |
| `stratify=` | 19% | 92% |

The same shift shows up on Kaggle and on GitHub. Between the two eras, these textbook leaks
became rare and the defensive practices became common, in human code as much as in agent code.

## The trap: one scanner, different precision by group

The pooled precision of 0.75 for UNSUPERVISED_STEP hid very different numbers by group:

- Group A: 1 of 5 in the blind sample.
- Group C: 14 of 15.

So after the key was opened, I checked every A and B flag for this pattern by hand, all 15. This
step goes beyond the pre-registration and is labelled as such.

| | Flags | Real | Why the false ones are false |
| --- | --- | --- | --- |
| A | 12 | 4 | scalers in `Pipeline`s or inside classes, fitted only on training data; `LabelEncoder` on the target |
| B | 3 | 3 | — |

Agent code is packaged differently from human code: classes, `__init__`-built scalers and
`Pipeline` definitions, where a 2020 notebook does `X = scaler.fit_transform(X)` at the top level.
A pattern written against the human style fires on the agent style for the wrong reasons. **A
static scanner's precision has to be measured per group before groups are compared**, or a style
difference turns into a false finding about safety.

Three of the 4 real agent cases share one shape: a scaler fitted on all of X inside a method,
followed by `cross_val_score` or a `TimeSeriesSplit` loop on the scaled matrix. It is the
textbook leak, moved into a class. The fourth is a top-level one-hot encoder in a notebook.

Verified hits (public code, recorded so the sample can be re-pulled):

| Group | Repository | Commit | Path |
| --- | --- | --- | --- |
| A | Shalin056/Earning-Intelligence | cac46cb5d3 | src/agentic/agentic_optimizer.py |
| A | jakehorton1228-droid/geopolitical--market-tracker | a243cffd03 | src/analysis/production_classifier.py |
| A | GReddyD/mle-mlflow | ca08176d96 | notebook/Practice type priznak.ipynb |
| A | sungh7/gait_analysis | 0aba39cd66 | core/v8_ml_enhanced.py |
| B | koradaappanna/Anemia-Prediction-using-ML-and-NLP | 0d8f83d38e | anemia_project/model/train_model.py |
| B | koushiktata/customer-churn-prediction | b27c7de20e | notebooks/EDA & Training.ipynb |
| B | yogendhurve/Machine-Learning | 7501405e56 | notebook/2. MODEL TRAINING.ipynb |

## What this does and does not show

- **Shows:** for resampling before the split and transformer fitting before the split, code
  committed with an agent marker in 2025–26 is about as clean as code committed without one, and
  both are much cleaner than 2019–22 code.
- **Does not show:**
  - whether any flagged score is inflated (only an audit measures that);
  - anything about leaks with no textual signature: post-outcome columns, duplicates across the
    split, time order, or groups split across train and test;
  - anything about how agents behave when asked for "the best score" (these are commits people
    chose to keep and push).
- **Bias:**
  - Group B contains unmarked agent code, which pulls A and B together.
  - The library-name keywords lean toward people who describe their commits.
  - Group A is two-thirds Claude.

## Consequence for the project

ADR-030 said: if group A shows a clear excess of a pattern, design the agent experiment around
it. It does not. The leaks that remain are the ones that need running the code and knowing the
data, which is what `edml audit` measures and a static scan cannot. An agent experiment is still
possible, but it should target those leaks (time order, post-outcome features, group overlap),
not the textbook ones measured here.

---

## ADR-031: four non-textbook patterns, same 900 files (2026-12-20)

[ADR-031](../decisions/031-the-leaks-a-textbook-scan-misses.md) was pre-registered at `f688005`,
before the patterns ran. The files are cached locally, so the rescan took 37 seconds; the
original collection took 4 hours. I read 51 flags blind, with the group hidden, and saved the
judgments before opening the key. The pre-registered rule: a pattern is not interpreted if its
precision is below 0.7 in any group with 5 or more flags. If a group has 10 or fewer flags, every
one is checked and the verified count is reported.

| Pattern | Flags A / B / C | Real A / B / C | Interpreted? | Why flags were false |
| --- | --- | --- | --- | --- |
| FIT_ON_TEST | 5 / 1 / 9 | 1 / 0 / 6 | no (A 0.20) | PCA fit on test only for a plot; `PolynomialFeatures` (learns nothing); an unlabeled Kaggle test set; teaching code showing the wrong way on purpose |
| RANDOM_SPLIT_ON_TIME_DATA | 5 / 9 / 10 | 0 / 4 / 3 | no (A 0.00, B 0.44, C 0.30) | a date used as a feature on independent records is not a temporal leak |
| SELECT_ON_TEST | 1 / 1 / 3 | 1 / 1 / 3 | every flag checked | — |
| THRESHOLD_ON_TEST | 2 / 1 / 4 | 1 / 0 / 0 | every flag checked; 1 of 7 real | PR and ROC curves only plotted; `argmax` used for something else |

**Verified leaks of the four kinds, per 300 files: agent 3, recent human 5, pre-ChatGPT 12.** The
real random-split cases are clustered: B's 4 come from 2 repositories (3 are near-copies in one
fraud project), and C's 3 come from 1 repository of drone telemetry.

The real cases do show what the textbook scan missed:
- a model **fit on the test set** and scored there;
- **consecutive sensor readings** split at random, so near-identical neighbours sit on both
  sides;
- **per-client rolling-history features** followed by a random split;
- the model, the feature subset or the decision threshold **chosen by its test score**.

None of these is more common in agent code.

**Where this leaves the static approach.** Across nine patterns, agent-marked code is never
measurably leakier than recent human code. Code from 2019–22 is leakier on almost every pattern.
The patterns that would matter most, temporal leakage above all, have low precision by text
alone: whether a random split leaks depends on what the rows *are*, which only the data and a
run can show. A static scan cannot tell those apart. The next measurement of what is common has
to run code: `edml audit` on real repositories with their data, or an agent experiment whose
output is audited.

Verified-leak rows (public code, recorded so the sample can be re-pulled):

| Group | Pattern | Repository | Commit | Path |
| --- | --- | --- | --- | --- |
| A | FIT_ON_TEST | adithyasn1797/mlops-study | 5aa0eff1ca | backup/Untitled.ipynb |
| A | SELECT_ON_TEST | babyish23/AIoT-DIC2- | 4c56658e63 | mlr_workflow.py |
| A | THRESHOLD_ON_TEST | frederick-douglas-pearce/sportswear-esg-news-classifier | 4783a583a8 | notebooks/fp2_model_selection_tuning.ipynb |
| B | RANDOM_SPLIT_ON_TIME_DATA | bhagyalaxmitm203-code/ExcelR-Data-Science-Project | e4ef54781f | 1.PROJECT,P716- Bike Rental.ipynb |
| B | RANDOM_SPLIT_ON_TIME_DATA (×3) | KR00000/raud-detection-in-financial-transactions-using-metaheuristic-methods-for-highly-imbalanced-datasets | 42909340c1 | notebooks/GA/RF/GA/*_RandomForest_feature_1_GA.ipynb |
| B | SELECT_ON_TEST | dvmanassrujan/Student_AI_Study_Multi_Assistant_Testing1-main | 37c12df375 | machine_learning/train_models.py |
| C | FIT_ON_TEST (×6) | ThummalaDedipya/TechnoHacktober-2022 (×2), Meiwei1988/Random_Forest_for_RHEAs, Genet-Abay/real-estate-price-prediction, led156/2022-2, new-superuser-alt9193/DeepLearning | — | see `realworld/results/agent_scan/C.jsonl` |
| C | RANDOM_SPLIT_ON_TIME_DATA (×3) | twolf190/Valkyrie | 61a2898058 | ML/XGBoost/ML_XGBoost_{Hover,QuickStop,Surface}.ipynb |
| C | SELECT_ON_TEST (×3) | qnbhd/cmn-sim (×2), NoirCade/MS-AI-School | — | see `C.jsonl` |
