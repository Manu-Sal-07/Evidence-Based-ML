# Clause 3 on a pre-screened sample (ADR-026)

**Status:** pre-registered 2026-12-17. The rule lives in
[ADR-026](../decisions/026-clause-3-on-a-pre-screened-sample.md) and was committed before any
notebook was listed. Results are appended below only after the run.

---

## Sample 1 — 2026-12-17

Listing: `kaggle kernels list --search smote --kernel-type notebook --sort-by voteCount
--page-size 100 -v` (`--language python` is rejected by the API; see ADR-026's amendment).

| Stage | Count |
| --- | --- |
| Listed | 100 |
| Not Python (55 R Markdown, 11 R) | 66 |
| Python, no resampling before the first split | 34 |
| Of which use the removed `fit_sample` name | 13 |
| **Passed the pre-screen** | **0** |

Nothing was audited. The listing's mechanics, not any audit result, motivated sample 2.

---

## Sample 2 — 2026-12-17

Listing: `kaggle kernels list --dataset <d> --sort-by voteCount --page-size 100 -v` for
`fedesoriano/stroke-prediction-dataset` and `blastchar/telco-customer-churn` (ADR-026's amendment,
committed before listing).

| Stage | Count |
| --- | --- |
| Listed (100 per dataset) | 200 |
| Not Python | 9 |
| Python, neither pattern (A) nor (B) | 151 |
| Imports a library the image does not carry | 23 |
| Protocol check failed | 1 |
| **Passed the pre-screen, all audited** | **16** |

Fewer than 20 passed, so all 16 were audited. Every row below is the **final** run, in Docker,
at commit `66ec626`, through `DockerEnvironments` (ADR-027) exactly as `edml audit --docker`
runs it. `†` marks a verdict that depended on a fix made after the notebook was seen
(ADR-026's rule): the Kaggle working directory (`60e7d29`), the capture written before kernel
shutdown (`60e7d29`), the legacy trace image and the sampler-hook fix (`66ec626`).

| Notebook | Image | Verdict | Claimed → corrected | Why |
| --- | --- | --- | --- | --- |
| ebrahimmerza/customer-churn-classification-ml-logre-xgboost | current | **INFLATED** | 0.8364 → 0.7746 | SMOTE on all 7,032 rows before the split; drop 0.0633, CI [0.0538, 0.0728] |
| nitinchoudhary012/brain-stroke-prediction-99-accuracy † | legacy | **INFLATED** | 0.9616 → 0.9130 | RandomOverSampler on all rows before the split; drop 0.0471, CI [0.0430, 0.0512] |
| sprakshith/stroke-prediction-beginner-s-guide † | legacy | **INFLATED** | 0.9393 → 0.8950 | SMOTE on all rows before the split; drop 0.0394, CI [0.0325, 0.0463] |
| oscarmedina7/telco-customer-churn-prediction-with-ml † | current | TRUSTWORTHY | 0.7814 | SMOTE on the training split only; the pre-screen's (B) matched a CV on resampled *training* rows, not the claim |
| dmitryuarov/stroke-eda-prediction-with-6-models † | legacy | UNVERIFIABLE | 0.9237 | reproduced; a pre-split transformer move could not be tested |
| redhunter20/stroke-prediction-rf-acc-93 | current | UNVERIFIABLE | 0.9311 | replay diverged by 0.0062 (tolerance 0.005) |
| shubhendumishra11/stroke-prediction | current | UNVERIFIABLE | 0.9777 | claim is a search's own `best_score_` |
| rachidyz/eda-and-modeling-for-predicting-stroke † | legacy | UNVERIFIABLE | 0.5085 | claim is a search's own `best_score_` |
| tanmay111999/stroke-prediction-effect-of-data-leakage-smote † | legacy | UNVERIFIABLE | 0.5 | a needed step recorded no data fingerprint |
| tanmay111999/telco-churn-eda-cv-score-85-f1-score-80 † | legacy | UNVERIFIABLE | 0.8311 | a needed step recorded no data fingerprint |
| gokulrajkmv/stroke-dataset-eda-predictive-modeling † | legacy | UNVERIFIABLE | 0.4578 | the final fit's data is not the split's training partition |
| mennatallah77/stroke-prediction-with-99-accuracy | current | UNVERIFIABLE | — | no claimed score identified |
| casper6290/strokeprediction-99-acc | both | UNVERIFIABLE | — | `IndexError` in the notebook, in both images |
| redpen12/12-classification-models-detailed-explanations | both | UNVERIFIABLE | — | needs scikit-learn ≥1.2 (`class_weight`) and <1.7 (`multi_class`): neither image |
| ahmedashrafahmed/customer-churn-prediction-eda-and-model-98-acc | both | UNVERIFIABLE | — | `sparse=` in current; a cell exceeded 1800 s in legacy |
| mahdialfred/multi-models-handle-imbalanced | both | UNVERIFIABLE | — | fails in both images (`float.round`; `lbfgs` with `l1`) |

**Result: 3 INFLATED, 1 TRUSTWORTHY, 12 UNVERIFIABLE.**

### Verification of each CONFIRMED finding, by hand (ADR-026 (a)–(c))

All three pass.

- **(a) The pattern is on the path to the claim.** ebrahimmerza: `SMOTE().fit_resample(X, y)` on
  all 7,032 rows → 10,326, then `train_test_split`, then the LightGBM accuracy that is claimed.
  nitinchoudhary012 (cells 20–25): `RandomOverSampler(sampling_strategy='minority').fit_resample`
  on all rows, then `train_test_split(..., stratify=y_sample)`, then the CatBoost accuracy.
  sprakshith (cells 14–16): `SMOTE(random_state=2).fit_resample(X, y)`, then `train_test_split`,
  then `make_pipeline(StandardScaler(), RandomForestClassifier())` scored on `X_test`.
- **(b) The replay reproduced the claim within 0.005:** 0.0000, 0.0000 and 0.0014.
- **(c) The correction comes from moving only that step:** in each, `MOVE_RESAMPLING_INTO_FOLDS`
  is the only CONFIRMED finding and the corrected score is that one intervention's.

### What a careful reader should discount

- **Selection bias, by design.** The sample was pre-screened for the leak. These three show that
  edml verifies and measures a real inflation; they say nothing about how common one is.
- **Two of the three depend on fixes made after the notebooks were seen** (†): without the
  working-directory fix sprakshith could not find its data, and without the legacy image and the
  sampler-hook fix neither notebook ran or showed its resampler. Each fix is general, tested,
  and left the 33-case benchmark unchanged (0 diffs in 34 files).
- **The claims are the scores each notebook printed in its sandbox run**, not the published
  Kaggle outputs, which the API's copies did not include. Two notebooks fix no random seed
  (nitinchoudhary012's oversampler, sprakshith's forest), so their printed claim moves between
  runs (0.9592 / 0.9630 / 0.9616; 0.9410 / 0.9393). The drop does not: 0.0449 / 0.0471 and
  0.0390 / 0.0394 across independent audits.
- **nitinchoudhary012's ColumnTransformer: missed, then fixed and measured.** It also fits a
  `ColumnTransformer` (imputer, scaler, one-hot) on every row before the oversampler, which the
  audit at first did not report: it compared each transformer's row count with the split's, and
  the oversampler in between changes that count. Fixed 2026-12-19 (`full_data_rows` in
  `inspect/structural.py`, tested). Re-audited: the transformer move is **CLEARED** (drop
  −0.0015) and the resampling stays CONFIRMED (drop 0.0463), so the corrected score above was
  not overstated. This re-audit came after the table was fixed and does not replace it.
