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

*(appended after the run)*
