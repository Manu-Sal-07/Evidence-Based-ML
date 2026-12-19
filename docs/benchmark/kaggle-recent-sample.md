# Recent notebooks, frozen code (ADR-029)

**Status:** pre-registered 2026-12-19 in
[ADR-029](../decisions/029-a-fresh-sample-of-recent-notebooks-with-frozen-code.md), committed
(`ed27136`) before any notebook was listed. Frozen code: **`a4ca244`**, the commit that was `HEAD`
when the first audit started; both trace images were rebuilt from it.

---

## Sample 3 — 2026-12-19

### Listing

| Dataset | Listed (pages 1–3, newest first) | Last run on or after 2026-09-20, not seen in samples 1–2 |
| --- | --- | --- |
| `fedesoriano/stroke-prediction-dataset` | 300 | 62 (3 skipped as already seen) |
| `blastchar/telco-customer-churn` | 300 | 208 |
| `mathchi/diabetes-data-set` | — | dropped: the API answered "Not found" |
| **Total** | 600 | **270** |

### Pre-screen (same rule as sample 2)

| Stage | Count |
| --- | --- |
| Not Python | 1 |
| Neither pattern (A) nor (B) | 262 |
| Imports a library the image does not carry (`kagglehub` 3, `shap` 2, `statsmodels`, `cvxpy`, `optbinning`) | 5 |
| Passed | 2 |
| — of which: reads competition data the API refuses until its rules are accepted on kaggle.com (`playground-series-s3e2`); not accepted on the user's behalf | 1 |
| **Audited** | **1** |

**What the screen itself shows about recent work** (269 recent Python notebooks, static reading):

| | Notebooks |
| --- | --- |
| Resample at all (`fit_resample`) | 26 |
| Resample inside an imbalanced-learn pipeline (fitted per fold) | 15 |
| Use class weights instead (`class_weight="balanced"`, `scale_pos_weight`) | 104 |
| Pattern (A): resample before the first split | **1** |
| Pattern (B): cross-validate after resampling | 6 |

The leak ADR-026's sample was built around is rare in recent notebooks on these datasets: one in
269. Read with care: this is a keyword screen of two datasets, not a measurement, but it agrees
with the Kaggle pilot (0 INFLATED in 11 recent competition notebooks).

**Kaggle's data paths have changed.** 145 of the 270 read
`/kaggle/input/datasets/<owner>/<slug>/file`, against 13 reading the older
`/kaggle/input/<slug>/file`. The sandbox maps all of `/kaggle/input`, so edml serves both as long
as a case places its data at the path the notebook reads; sample 3's cases carry both layouts.
This is case preparation, not a code change.

### Result, frozen code

| Notebook | Verdict (frozen `a4ca244`) | Why |
| --- | --- | --- |
| artembaliuk/telco-churn-model-selection-shap-bagging-vot | UNVERIFIABLE | the run stopped in the current image with `PicklingError: Could not pickle the task to send it to the workers`; in the legacy image, scikit-learn 1.1 predates `BaggingClassifier(estimator=)` |

**The PicklingError is edml's bug, not the notebook's.** The notebook runs SMOTE on all rows
before `train_test_split` (pattern A) and later fits `StackingClassifier(..., n_jobs=-1)`. joblib
sends `cross_val_predict` to its worker processes by pickling it. The trace hooks had given each
module its own wrapper, so the name no longer resolved to the same object, cloudpickle fell back
to pickling the wrapper by value, and the hooks' thread-local state cannot be pickled. The same
failure would hit any scorer built from a metric (`make_scorer(f1_score)` with `n_jobs=-1`).
Without the hooks the cell runs; with them it fails, reproduced in the image with a single
decision tree. Recorded here per ADR-029 and fixed only after the frozen run; see below.

### After the fix (does not replace the frozen verdict)

Fixed in the hooks (`_patch_function`: one wrapper per function, installed in its home module
and every module that re-exports it, so it pickles by reference and a worker loads the original).
Tested locally and in the container (`test_parallel_work_*`, both failing before the fix); unit
695, golden 23, Docker 29, benchmark 0 diffs in 34 files. Then re-audited:

| Notebook | Verdict after the fix | Claimed → corrected | Drop, 95% CI (10 repeats) | Replay error |
| --- | --- | --- | --- | --- |
| artembaliuk/telco-churn-model-selection-shap-bagging-vot | **INFLATED** | 0.9089 → 0.8369 (StackingClassifier ROC AUC) | 0.0729 [0.0630, 0.0829] | 0.0000 |

Hand verification (ADR-026 (a)–(c)): (a) cell 16 runs `SMOTE().fit_resample` on all 7,043 rows,
cell 17 splits the resampled rows, and the claim is cell 26's StackingClassifier ROC AUC on that
split's test part (the frozen run, which crashed in cell 26, had identified an earlier score,
0.8188); (b) the replay is exact; (c) the only CONFIRMED finding is `MOVE_RESAMPLING_INTO_FOLDS`.
The transformer move (LabelEncoder in a loop and MinMaxScaler, both written back into the frame
before the split) is UNVERIFIABLE: not every step could be traced into the model's input columns,
so moving some of them would not test the hypothesis. Both are unsupervised; in the one sample-2
notebook where such a move could be measured, it was CLEARED.

**What this sample shows, and does not.** On frozen code, edml audited the single recent notebook
that passed the screen and could not finish it, because of its own bug. After that bug was fixed,
it verified the inflation. So the frozen result is **0 verified of 1**, and the honest reading of
the post-fix result is the same as sample 2's †: a real inflation, verified after a fix made once
the notebook had been seen. What the sample adds is not a fourth count: it is that the leak is
rare in recent work (1 in 269), that a parallel-training bug which would have broken audits of
many modern notebooks was found and fixed, and that Kaggle's new data paths are now handled.
