# Following the caller: audits of models trained inside functions (ADR-035)

Pre-registered in ADR-035 (`4464559`), run 2026-12-20 with edml frozen at `4464559`. The setup
is otherwise the same as ADR-034:
- the same repositories at the same commits;
- 5 repeats, 4 cases in parallel, the whole repository mounted (`--root`).

The new entry rule is `app.audit.entry_points.find_entry_points`: the file that, run on its own,
reaches a `.fit` through the repository's imports and functions, and whose reach reads data,
splits and scores. **This time the run was not stopped and no fix was made mid-run.**

## Screening: where training lives

| | A agent | B recent | C 2019–22 |
|---|---:|---:|---:|
| repositories | 220 | 225 | 219 |
| with an entry point (ADR-035) | **105 (48%)** | 136 (60%) | 145 (66%) |
| with a candidate under ADR-034's one-file rule | 64 | 105 | 147 |
| entry point trains **through a function call** | **79 of 105** | 83 of 136 | 16 of 145 |
| entry point **fits at top level** | 26 | 53 | **129** |
| entry point reaches more than one file | **78** | 65 | 20 |
| eligible | 43 | 77 | 86 |
| audited (seed 35) | 40 | 40 | 40 |

This is the structural difference, measured:
- **2019–22 code fits at the top of one file.** 129 of its 145 entry points do.
- **Agent code calls a training function, usually across several files.** 79 of 105 do.
- Following the caller adds 41 agent repositories (64 → 105) and 31 recent human ones. It adds
  none in 2019–22, which never needed it.
- 108 agent repositories still have no entry point. Their training is reached only from a web
  endpoint, or from nothing. ADR-035 leaves those out, because edml would have to invent the call.

## Verdicts

| | A agent | B recent | C 2019–22 |
|---|---:|---:|---:|
| INFLATED (verified) | 1 | 1 | 0 |
| TRUSTWORTHY (verified) | 4 | 11 | 4 |
| UNVERIFIABLE | 35 | 28 | 36 |
| *ADR-034, same groups: auditable (not UNVERIFIABLE)* | *3* | *7* | *4* |
| **ADR-035: auditable** | **5** | **12** | **4** |

**The two INFLATED results were already verified in earlier rounds,** and the numbers are
unchanged:
- A `lnbn1996/cns_nc` (hotel bookings, ADR-034): ROC AUC 0.852 → 0.781, from duplicate records
  across a random split.
- B `raisul-labs/heart-disease-api` `train_model.ipynb` (heart.csv, ADR-032): 1.00 → 0.81, from
  duplicates and group overlap.
- The draw found no new inflation.

**All 19 TRUSTWORTHY verdicts were checked by hand: 10 had been checked in earlier rounds and 9
are new.** All are correct. The ones worth naming:
- **B `AlexanderIgitkhanyan09/bank-marketing-ml`.** It is the textbook `duration` leak: a call's
  length is known only after the outcome. Here it is handled correctly. The author keeps a
  `with_duration` model as a labelled benchmark, and the final model excludes the column. The
  claimed ROC AUC of 0.788 is the model without `duration`, which is right.
- **A `shyamgunturi/House-Price-Prediction`, `src/train.py`.** The training is in `main()` and
  the preprocessing in `src/features.py`. It is exactly the multi-file shape ADR-034 could not
  reach.
- **B `cyffrezynedd` lab4 and `ayaanshaikh15`.** Both deduplicate before the split, which
  prevents ADR-032's pattern.

**"No claimed score"** has dropped: A 9 → 2, B 3 → 2, C 1 → 2. Two changes produced it:
following the caller, and the `classification_report` claim (`f3611a9`).

**UNVERIFIABLE reasons, A / B / C:**

| | A | B | C |
|---|---:|---:|---:|
| data or a file not in the repository | 10 | 15 | 19 |
| the code itself failed | 11 | 4 | 9 |
| score not traceable to the training partition / evaluation shape | 4 | 6 | 4 |
| library not in the image (via the repository's own modules) | 5 | 0 | 0 |
| no claimed score identified | 2 | 2 | 2 |
| other (replay diverged ×2, target-proxy ambiguity, budget, relative import, no split) | 3 | 1 | 2 |

**What "the code itself failed" contains (24 cases).** Most of these are the code's own bugs:
NaN into LogisticRegression, a parameter the class does not have, an undefined name, a missing
column. Four groups are about edml or its screen. They are recorded here for a follow-up, not
fixed mid-run:
- **1 is an edml limitation.** `Ankush-S803/Heart-Diease-Prediction` imports from its own
  `app.ml`, which resolves to edml's `app` package. This is ADR-033's recorded shortcut, now
  seen once.
- **3 entry points need command-line arguments** (argparse `required`). edml cannot invent
  them (ADR-014). A future rule could skip such files and take the next entry point.
- **5 use the network in ways the screen's `NEEDS_NETWORK` missed** (a URL passed to a loader).
- **3 need optional libraries the image lacks:** `tabulate`, `openpyxl`, `fastparquet`.

## What it shows

- **Following the caller is what makes agent code auditable.** Agent repositories with an entry
  point went from 64 to 105, and the audited agent repositories that reached a verdict went from
  3 to 5. Recent human ones gained too (7 → 12). Pre-2022 code did not change.
- **Still no agent excess in leakage.** There is 1 inflation in 40 in both the agent group and
  the recent human group, and both are duplicate rows across a random split. It agrees with
  ADR-030 to ADR-034.
- **The ceiling is now data and runnability, not edml's reach.** The largest UNVERIFIABLE causes
  are data not committed and code that does not run as committed.

Reproduce: `uv run python -m realworld.caller_audit build`, then `... run --workers 4`.
