# Kaggle pilot: can edml even replay Kaggle notebooks?

**Status:** pre-registered 2026-12-10, before any notebook was downloaded. Results are appended
below this line only after the run; nothing above it changes once committed.

## Why this exists

ADR-023 closed the week-6 gate as failed: 12 public tutorial notebooks were run and all 12
stopped at UNVERIFIABLE. Kaggle is a better population (learners working fast, data attached,
and a hidden final score to compare a notebook's own claim against), but Kaggle code has a
different shape from tutorials. This pilot measures, cheaply and **before any new feature is
built**, how many Kaggle notebooks the existing tool could replay at all.

It does not reopen the gate. If the pilot says Kaggle is worth pursuing, reopening clause 3 on
a Kaggle sample needs its own ADR, written before that sample is audited.

## Sampling rule (fixed before looking)

- **Competitions:** Kaggle Playground Series Season 4, episodes 1-3:
  `playground-series-s4e1`, `playground-series-s4e2`, `playground-series-s4e3`. Chosen by series
  and order (all tabular, all ended in 2024, each with a private leaderboard), not by any
  reputation for leakage.
- **Notebooks:** for each competition, the top 10 by `voteCount`, Python, kernel type
  `notebook`, via the official API (`kaggle kernels list` / `kaggle kernels pull`). No
  scraping. 30 notebooks in total. No substitutions: a notebook that fails to download is
  counted as a failure, not replaced.
- Notebooks and competition data stay local and are not committed; this file records each
  notebook's reference so the sample can be re-pulled.

## What is measured (no full audit, existing code only)

For each notebook's code cells, using `realworld/discover.py`'s existing patterns:

1. **Has a protocol:** a split or cross-validation (`SPLITS`) and a supervised metric
   (`SUPERVISED_METRIC`).
2. **Libraries available:** every import is in the trace image (`missing_from_image`).
   LightGBM / XGBoost / CatBoost are expected to be the common failure here.
3. **No other network:** no `NEEDS_NETWORK` match. Reading `/kaggle/input/...` is the
   competition's own data, obtainable through the API, and is not counted as network.
4. **Replayable shape:** uses `train_test_split`, `cross_val_score` or `cross_validate` — the
   only two shapes `reconstruct/plan.py` can rebuild. A notebook whose only validation is a
   hand-written fold loop (`for ... in kf.split(...)`) is counted separately, because that is
   the specific gap a future feature would close.

A notebook is a **candidate** if it passes 1-4.

## Decision thresholds (fixed before looking)

- **>= 10 candidates of 30:** Kaggle is worth pursuing as-is; next step is an ADR for a Kaggle
  sample and a full audit run.
- **<= 2 candidates:** Kaggle is not worth pursuing with the current tool; record why.
- **3-9:** report the breakdown, especially how many fail *only* on (2) or only on the
  hand-written fold loop, since those name the two features that would move the number. The
  decision then goes to Sri, with the counts, rather than being made here.

## Limits stated up front

- This is static analysis of the code, not a run. A candidate can still fail at run time
  (memory, an import inside a function, a data path). The pilot can over-count, never
  under-count, the replayable share, so a low number is decisive and a high number is not.
- Licence: Kaggle's terms for public notebooks are not verified in this pilot. Nothing is
  republished from them; only references and counts are recorded here.

---

## Results

*Run 2026-12-10. All 30 notebooks downloaded through the official API; none failed, none substituted.*

| Check | Pass (of 30) |
|---|---|
| 1. Has a protocol (split + supervised metric) | 28 |
| 2. Every import in the trace image | **1** |
| 3. No other network fetch | 30 |
| 4. Replayable shape present | 26 |
| **Candidates (1-4)** | **1** |

**Decision, by the pre-registered rule: <= 2 candidates, so Kaggle is not worth pursuing with
the current tool.** The one candidate is `ravi20076/playgrounds4e01-eda-baseline`.

> **Correction 2026-12-10: the true count was 0, not 1.** That one candidate was a false positive
> from a bug in `realworld/available.imported_modules`: one unparseable line anywhere in a
> notebook (here, a `! pip install ... \` continued onto a second line) made it return no imports
> at all, which `missing_from_image` read as "nothing missing". The notebook imports CatBoost.
> Fixed with regression tests; the decision is unchanged, since 0 is also <= 2. The two addenda
> below are corrected the same way: 4 -> 3 and 6 -> 5.

**Why:** almost entirely check 2. LightGBM and XGBoost are each missing in 24 of 30 notebooks,
CatBoost in 19, Optuna in 17, then a long tail (`category_encoders` 9, `tqdm` 7, `shap` 6,
`tensorflow` 6). 24 notebooks fail *only* on libraries; none fails only on a hand-written fold
loop. The network and protocol checks, which killed the GitHub tutorial sample, are not the
problem here: 30 of 30 have no other network fetch, and 28 of 30 have a protocol.

**Information for a future decision, not a result of this pilot:** if the trace image also
carried LightGBM, XGBoost, CatBoost and Optuna, 8 of 30 would pass checks 1-4 (the candidate
above, plus `aspillai/bank-churn-dataset-classification-lightgbm`,
`hardikgarg03/bank-churn-random-forest-xgboost-and-lightbgm`,
`hardikgarg03/obesity-risk-random-forest-xgboost-96-2-accuracy`,
`kapturovalexander/kapturov-s-solution-of-ps-s4e3`,
`moazeldsokyx/pgs4e2-highest-score-lgbm-hyperparameter-tuning`,
`mouadberqia/bank-churn-prediction-beginner-friendly-0-88959`, `vishnupriyagarige/obesity-risk`).
That is still below the pre-registered 10, it is a static over-count (stated in the limits
above), and 3 of the 8 also contain a hand-written fold loop, so their claimed score may not come
from a shape `reconstruct/plan.py` can rebuild. Not verified either: whether the trace hooks
capture a fit by these libraries at all. LightGBM and XGBoost expose scikit-learn-style
estimators; CatBoost does not subclass scikit-learn. 8 notebooks also run `pip install` in a cell.

**The 30 notebooks sampled** (references only; nothing republished):

- `playground-series-s4e1`: abdmental01/bank-churn-lightgbm-and-catboost-0-8945,
  akhiljethwa/playground-s4e1-eda-modeling-xgboost, aspillai/bank-churn-dataset-classification-lightgbm,
  aspillai/bank-churn-catboost-0-89626, arunklenin/ps4e1-advanced-feature-engineering-ensemble,
  mouadberqia/bank-churn-prediction-beginner-friendly-0-88959, iqbalsyahakbar/ps4e1-3rd-place-solution,
  hardikgarg03/bank-churn-random-forest-xgboost-and-lightbgm, getanmolgupta01/bank-churn-eda-catboost-lgbm-xgboost,
  ravi20076/playgrounds4e01-eda-baseline
- `playground-series-s4e2`: ddosad/ps4e2-visual-eda-lgbm-obesity-risk, ravi20076/playgrounds4e02-eda-baseline,
  hardikgarg03/obesity-risk-random-forest-xgboost-96-2-accuracy, lucamassaron/easy-peasy-eda-xgboost-is-all-you-need,
  chinmayadatt/obesity-risk-prediction-multi-class-0-92160, samlakhmani/easy-92-196-single-model,
  vishnupriyagarige/obesity-risk, thomasmeiner/ps4e2-eda-feature-engineering-modelling,
  moazeldsokyx/pgs4e2-highest-score-lgbm-hyperparameter-tuning, divyam6969/best-solution-multiclass-obesity-prediction
- `playground-series-s4e3`: lucamassaron/steel-plate-eda-xgboost-is-all-you-need,
  arunklenin/ps4e3-steel-plate-fault-prediction-multilabel, abdmental01/ps4e3-light-gbm-pycaret-clean-solution,
  ravi20076/playgrounds4e03-eda-binaryclassifier, kapturovalexander/kapturov-s-solution-of-ps-s4e3,
  mehakiftikhar/ps4e3-steel-defect-prediction-xgboost, thiagomantuani/ps4e03-steel-plate-defect-for-beginners,
  ddosad/ps4e3-starter-eda-lgbm-steel-plate-defects, mfmfmf3/clean-code-steel-plate-fault,
  nazimcherpanov/0-8922-steel-plate-defect-prediction

The pilot script was a one-off and is not in the repository; its four checks are exactly the ones
named above, built from `realworld/discover.py`'s `SPLITS`, `SUPERVISED_METRIC` and `NEEDS_NETWORK`
and `realworld/available.py`'s `missing_from_image`, with the replayable-shape pattern
`train_test_split|cross_val_score|cross_validate`.

### Addendum 2026-12-10, after the pre-registered result above (informational; it changes nothing above)

LightGBM 4.7.0 and XGBoost 3.4.1 (`xgboost-cpu`) were added to the trace image (ADR-017
amendment), and verified end to end by `tests/integration/test_docker_audit_boosting.py`: two
golden fixtures with only the model swapped are CONFIRMED, with corrected scores 0.0059
(LightGBM) and 0.0058 (XGBoost) from a truth computed in the same image. Re-running the four
static checks on **the same 30 notebooks**, unchanged, against the regenerated
`realworld/available.json`: **4 candidates**, up from 1 -- the one above, plus
`aspillai/bank-churn-dataset-classification-lightgbm`,
`hardikgarg03/bank-churn-random-forest-xgboost-and-lightbgm` and
`hardikgarg03/obesity-risk-random-forest-xgboost-96-2-accuracy`. Still static, still an
over-count, and two of the four contain a hand-written fold loop. The largest remaining
blockers are now CatBoost (19 notebooks) and Optuna (17).

### Addendum 2026-12-10, second (informational; it changes nothing above)

Optuna 5.1.0 added to the trace image (it brings `tqdm`, also counted below). Verified end to end
by `test_an_optuna_tuned_model_bug_is_confirmed_and_corrected_to_the_truth`: SMOTE before the
split, then a 5-trial Optuna search on the leaked training set, then a final LightGBM fit --
CONFIRMED, drop 0.289 [0.269, 0.309], corrected 0.6995 against a truth of 0.7100 (error 0.0105,
inside the 0.02 tolerance but about twice the untuned case's 0.0059). The trials cost little to
record: 107 trace events against 12 untuned, and a capture file of 794 KB against 790 KB, because
every trial reuses the same training data and only an unfitted copy of each model is kept.

Same 30 notebooks, same four checks: **6 candidates** -- the 4 above plus
`moazeldsokyx/pgs4e2-highest-score-lgbm-hyperparameter-tuning` and `vishnupriyagarige/obesity-risk`.
Four of the six have no hand-written fold loop. CatBoost (19 notebooks) is now the only large
blocker; the rest is a long tail (`category_encoders` 9, `shap` 6, `tensorflow` 6).

### Correction 2026-12-10 to both addenda

With the import-checker bug fixed (see the correction under the decision), `ravi20076/playgrounds4e01-eda-baseline`
is not a candidate in any state: it imports CatBoost. **After LightGBM/XGBoost: 3 candidates, not 4. After
Optuna: 5, not 6** -- `aspillai/bank-churn-dataset-classification-lightgbm`,
`hardikgarg03/bank-churn-random-forest-xgboost-and-lightbgm`,
`hardikgarg03/obesity-risk-random-forest-xgboost-96-2-accuracy`,
`moazeldsokyx/pgs4e2-highest-score-lgbm-hyperparameter-tuning`, `vishnupriyagarige/obesity-risk`.
CatBoost is now counted in 20 of the 30.

## Full audits of the 5 candidates (2026-12-10)

Competition data via the API after the rules were accepted; extra sources from each notebook's
metadata, or, where the metadata names none, a public upload byte-identical to an independent
second upload of the same file (bank: `shantanudhakadd/...`, sha256 `3996cd1f...`, matched by
`marslinoedward/...`; obesity: the declared `aravindpcoder/...`, `28b69910...`, matched by
`rashadulislamsumon/...`). Notebooks unmodified, run under the `/kaggle` layout (ADR-022 amended),
4 GB / 1 h limits.

| Notebook | Verdict | Why |
|---|---|---|
| `aspillai/bank-churn-dataset-classification-lightgbm` | UNVERIFIABLE | `LGBMClassifier.fit()` rejects `early_stopping_rounds`, removed in LightGBM 4 -- written for an older Kaggle image |
| `hardikgarg03/bank-churn-random-forest-xgboost-and-lightbgm` | UNVERIFIABLE | the final estimator's input could not be traced back to the training partition (claimed 0.8495) |
| `hardikgarg03/obesity-risk-random-forest-xgboost-96-2-accuracy` | INFLATED -> **false positive on manual check** | see below |
| `moazeldsokyx/pgs4e2-highest-score-lgbm-hyperparameter-tuning` | UNVERIFIABLE | pandas `.style` needs `jinja2`, absent; invisible to the import check because it is never imported directly |
| `vishnupriyagarige/obesity-risk` | UNVERIFIABLE | no claimed score was identified |

**Manual verification of the one CONFIRMED finding: rejected.** `hardikgarg03/obesity...` replayed
exactly (0.9680, diff 0.0000) and `DROP_COLUMN` on `Weight` was CONFIRMED: drop 0.0824
[0.0768, 0.0880], 10 repeats, corrected 0.8765. The hypothesis was that `Weight` "says far more
about the target (NMI 0.608) than the other features do (median 0.002); it may be recorded after
the outcome." It is not post-outcome: the target (obesity level) is defined from BMI, i.e. from
weight and height, and `Weight` is a legitimate feature present in Kaggle's test set. Removing
the strongest real predictor lowers the score whether or not it leaks.

**This is a design flaw, not a one-off.** A score drop after `DROP_COLUMN` is predicted equally by
"the column leaks" and "the column is the best legitimate feature", so it cannot confirm the
hypothesis it is used to confirm. The golden `post_outcome_column` fixture passes only because
its planted column really is post-outcome; no fixture had a strong *legitimate* column.

**Clause 3 count after this run: 0 verified inflations.**

**Fixed in the verdict policy (2026-12-10, ADR-018 amendment).** A dropped column now needs a
person's confirmation to be CONFIRMED. Re-audited after the change, the same notebook is
**UNVERIFIABLE**. `Weight` is SUSPECTED (drop 0.0824, `needs_confirmation: ["Weight"]`), and a note
asks the user to rerun with `--ask`. Its false INFLATED verdict is gone. This does not change the
clause-3 count: it was 0 before and remains 0.

## Addendum (2026-12-10): CatBoost and jinja2 added

Recounted with the same script and the same 30 notebooks: **11 candidates** pass checks 1-4,
up from 5. The six new ones are `abdmental01/bank-churn-lightgbm-and-catboost-0-8945`,
`ddosad/ps4e3-starter-eda-lgbm-steel-plate-defects`, `kapturovalexander/kapturov-s-solution-of-ps-s4e3`,
`mehakiftikhar/ps4e3-steel-defect-prediction-xgboost`,
`mouadberqia/bank-churn-prediction-beginner-friendly-0-88959` and
`nazimcherpanov/0-8922-steel-plate-defect-prediction`. They are not audited yet. Missing
libraries still exclude 14 notebooks, led by `category_encoders` (10), `shap` (6) and `tensorflow`
(6; out of scope, deep learning).

### Audits of the new candidates (2026-12-16)

| Notebook | Verdict | Why |
| --- | --- | --- |
| `abdmental01/bank-churn-lightgbm-and-catboost-0-8945` | UNVERIFIABLE | `LGBMClassifier.fit(verbose=...)` was removed in LightGBM 4. The notebook targets an older version. edml never rewrites user code (ADR-014), so this is version drift, not something to patch. |
| `mouadberqia/bank-churn-prediction-beginner-friendly-0-88959` | UNVERIFIABLE | Ran to completion (735 s), and the claimed score 0.8931 was identified. The score comes from a hand-written `for train_idx, val_idx in kf.split(X, y)` loop around a soft-voting ensemble. The reconstructor replays `cross_val_score` / `train_test_split` shapes only, so nothing was replayable. |

A first attempt returned UNVERIFIABLE for both in under a second, because the Docker daemon was
not running. Those results were discarded and the audits rerun. They are not counted.

The hand-written fold loop is present in 16 of the 30 pilot notebooks (check 4's note). It is
the most common evaluation shape on Kaggle that edml cannot reconstruct. Supporting it would
change the reconstructor's scope (ADR-014), so that is a decision, not a fix.

**Clause 3 count: still 0.** The four s4e3 candidates are pending a download (competition rules
not yet accepted).

### The four s4e3 candidates (2026-12-16)

| Notebook | Verdict | Why |
| --- | --- | --- |
| `ddosad/ps4e3-starter-eda-lgbm-steel-plate-defects` | **TRUSTWORTHY** | Replayed exactly (0.8978). The scaler fitted before the split was measured and CLEARED: drop -0.00004. |
| `nazimcherpanov/0-8922-steel-plate-defect-prediction` | **TRUSTWORTHY** | Replayed exactly (0.7228). No findings. The claimed number is one target's CV mean (one of seven per-target calls), not the notebook's average across targets. |
| `kapturovalexander/kapturov-s-solution-of-ps-s4e3` | UNVERIFIABLE | Every validation and tuning cell is commented out. The live code only fits the final models, so there is no score to check. Correct as UNVERIFIABLE. |
| `mehakiftikhar/ps4e3-steel-defect-prediction-xgboost` | UNVERIFIABLE | The claimed 0.8998 is the mean of seven separate per-target holdout AUCs. edml replays one scored model, not an aggregate of several. |

**Two edml bugs were found and fixed on the way.** The first audit of the two TRUSTWORTHY notebooks
was UNVERIFIABLE because of them:

- The replay dropped the metric's arguments, so `roc_auc_score(..., multi_class="ovr")` failed on a
  7-class target. Metric events now record allow-listed scalar arguments (`multi_class`,
  `average`, `pos_label`). These are filtered again on the host, because the trace is untrusted
  output, and passed back by the replay and the interventions.
- With several cross-validation calls, the replay used the first one, while the claimed score was
  another call's mean. The audit reported a divergence (0.8813 against 0.7228) that was its own
  mistake. It now replays the call whose mean equals the claimed score. The fidelity check caught
  the bug as designed, so no wrong verdict was produced.

**These are the first two real notebooks edml has replayed exactly and judged.** Both are
TRUSTWORTHY, and that is a correct result, not a failure. **Clause 3 count: still 0** verified
inflations. Of the 11 candidates, 2 are judged, 9 are UNVERIFIABLE (reasons above), and 1 was a
false INFLATED, since corrected.

## Final state of the 11 candidates (2026-12-16)

After ADR-024 (fold loops, per-target means), the post-split resampling fix and the ADR-018
amendment (an untested hypothesis blocks TRUSTWORTHY). Every notebook was audited by the full
Docker pipeline, unmodified.

| Notebook | Replay | Verdict | Why |
| --- | --- | --- | --- |
| `ddosad/ps4e3-starter-eda-lgbm-steel-plate-defects` | exact | **TRUSTWORTHY** | Scaler before the split measured: drop -0.00004, CLEARED. |
| `nazimcherpanov/0-8922-steel-plate-defect-prediction` | exact | **TRUSTWORTHY** | No hypotheses. The claim is one target's CV mean. |
| `mehakiftikhar/ps4e3-steel-defect-prediction-xgboost` | exact | **TRUSTWORTHY** | The claim is the mean of 7 per-target holdouts (0.8954). Before ADR-024 a single target's 0.8998 was picked, because it fell within 0.005 of the printed mean. |
| `mouadberqia/bank-churn-prediction-beginner-friendly-0-88959` | exact (2e-16) | UNVERIFIABLE | Fold-loop mean 0.8907. TF-IDF, PCA and label encoders fitted on all rows could not be tested: the frame was rebuilt, so the lineage was lost. Under the old policy this was TRUSTWORTHY. After ADR-025, and with the analysis limit raised to 3600 s, the TF-IDF and PCA inputs (175,034 × 1,000 dense) are over the capture's 50M-cell budget, so those steps cannot be refitted and it remains untested. |
| `hardikgarg03/bank-churn-random-forest-xgboost-and-lightbgm` | exact | **TRUSTWORTHY** | SMOTE after the split (correct) is now replayed. Time order measured and CLEARED. Label encoders written into the frame before the split are now traced (ADR-025): refitted per fold, change 0.0000, CLEARED. |
| `hardikgarg03/obesity-risk-random-forest-xgboost-96-2-accuracy` | exact | UNVERIFIABLE | `Weight` drop 0.082 needs a person's confirmation (ADR-018, 2026-12-10). It is a legitimate feature: a false INFLATED before that rule. |
| `moazeldsokyx/pgs4e2-highest-score-lgbm-hyperparameter-tuning` | exact | UNVERIFIABLE | `Weight` drop 0.116 needs confirmation. The same false positive, avoided on a notebook the rule was not written for. |
| `kapturovalexander/kapturov-s-solution-of-ps-s4e3` | n/a | UNVERIFIABLE | All validation code is commented out. There is no score to check. |
| `vishnupriyagarige/obesity-risk` | n/a | UNVERIFIABLE | No claimed score identified. Its accuracy comes from Optuna-tuned class thresholds. Out of scope; not investigated further. |
| `abdmental01/bank-churn-lightgbm-and-catboost-0-8945` | n/a | UNVERIFIABLE | `fit(verbose=)` was removed in LightGBM 4 (version drift). |
| `aspillai/bank-churn-dataset-classification-lightgbm` | n/a | UNVERIFIABLE | `fit(early_stopping_rounds=)` was removed in LightGBM 4 (version drift). |

**Totals:** 7 of 11 replay their claimed score exactly. 4 are TRUSTWORTHY, 7 UNVERIFIABLE and
**0 INFLATED**. **Clause 3: 0 verified inflations.**

### What the pilot showed

- **Replay works on real notebooks.** It reached 7 of 11, up from 0 at the start of the pilot.
  Every gap was in recognising the shape of a notebook's evaluation, and each fix was checked
  against the 33-case benchmark, which stayed unchanged throughout.
- **No inflation was found in this sample.** These are public, popular Playground notebooks. Their
  authors mostly split before resampling, or fitted only label-free transforms early. The two
  candidate leaks the tool raised (`Weight`, twice) were legitimate features. The verdict policy
  now routes such findings to a person instead of asserting them.
- **The remaining blockers are not edml's to remove:** library-version drift (2), notebooks with
  nothing to check (2), and lineage broken by rebuilding a frame (2). The last is addressed by
  ADR-025 (below).
- This is a sample of 30 notebooks, chosen by a rule fixed beforehand. It does not estimate how
  often Kaggle notebooks are inflated. It shows that these 11 are not, as far as edml can measure.

### Addendum 2026-12-16: column assignments traced (ADR-025)

A step whose output is written into the frame (`df[c] = enc.fit_transform(df[c])`) is now
linked to the model's input columns by value: the sandbox refits it on all rows and uses it
only where its output matches one input column exactly and uniquely. Re-audited the two
notebooks blocked by lineage:

- `hardikgarg03/bank-churn...`: the label encoders were found and refitted inside each fold.
  Change 0.0000, CLEARED, so the notebook is now **TRUSTWORTHY**.
- `mouadberqia/bank-churn...`: the move into folds was attempted, but refitting TF-IDF and PCA
  per fold inside a hand-written loop around a voting ensemble ran past the analysis
  container's 900 s limit. It is still **UNVERIFIABLE**, now with a time limit as the reason
  rather than lineage.

### Addendum 2026-12-17: a false CLEARED caught, and the 900 s limit raised

Re-auditing `mouadberqia` with the analysis limit raised to 3600 s (in the audit script only;
the default stays 900 s) gave **TRUSTWORTHY with a change of exactly 0.0000**. That was wrong.
A local reproduction of the notebook's shape showed that only the label encoder had been moved
into the folds (refitting a label encoder per fold reproduces the same codes, hence the zero),
while TF-IDF and PCA were silently skipped, and the finding still named all three as tested.
Three faults in ADR-025's first version, all fixed (see ADR-025's amendment):

1. Steps that could not be matched were dropped without a word, so a partial move was reported
   as a full CLEARED. A partial move can only under-correct; it is now UNVERIFIABLE, with each
   unmatched step and its reason.
2. Randomized PCA's `fit_transform` and `fit().transform()` differ (by ~1e-2 here); the refit
   always used the second and never reproduced the user's columns. The mode that does is used.
3. `.toarray()` between TF-IDF and PCA broke the fingerprint link. A step whose output is not in
   the frame is now joined to a later step whose input equals that output made dense.

Re-audited with the fixes:

- `hardikgarg03/bank-churn...`: still **TRUSTWORTHY**, now for a sound reason: every step was
  matched (label encoders only), and refitting label encoders per fold changes nothing.
- `mouadberqia/bank-churn...`: **UNVERIFIABLE**. The dense TF-IDF matrix (175,034 × 1,000 =
  175M cells) is over the capture's 50M-cell budget (`MAX_CELLS`, about 400 MB), so the steps
  that need it cannot be refitted. This is a deliberate memory limit, not a bug; lifting it would
  mean capturing ~1.4 GB per run.

Benchmark unchanged (0 differences in 34 files). **Totals: 4 TRUSTWORTHY, 7 UNVERIFIABLE,
0 INFLATED. Clause 3: still 0 verified inflations.**

The 33-case benchmark was unchanged (0 differences in 34 result files). **Totals: 4 TRUSTWORTHY,
7 UNVERIFIABLE, 0 INFLATED. Clause 3: still 0 verified inflations.**
