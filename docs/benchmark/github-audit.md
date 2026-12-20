# GitHub ML code audited with its own data (ADR-032)

**Status:** pre-registered 2026-12-20 in
[ADR-032](../decisions/032-audit-github-ml-code-with-its-own-data.md) (`d29f7ab`), amended before
any audit (`2ae84e8`). Frozen code: **`2ae84e8`**. 31 cases ran in Docker, 4 in parallel: 36
minutes of wall clock for 104 minutes of audit time (2.9× faster). The longest case took 33.5
minutes, which bounds the run.

## Who could be audited

Population: ADR-030's 900 files (300 per group). Eligibility is runnability only.

| | A agent-marked | B recent human | C pre-ChatGPT |
| --- | --- | --- | --- |
| Reads no data file | 120 | 86 | 46 |
| No split edml can recognise and replay | 108 | 91 | 49 |
| A data read through a variable or f-string | 44 | 68 | 37 |
| Data outside the file's directory, or not in the repo | 6 | 35 | 117 |
| Needs the network, or a missing library | 19 | 14 | 23 |
| Not drawn (more than 40 eligible) | 0 | 0 | 19 |
| **Audited** | **3** | **6** | **22** |

**Agent-written ML code is rarely a runnable single file.** 120 of the 300 agent files read no
data at all: they are modules whose functions take a DataFrame as an argument, or that read a
path from config. So a file-level audit says very little about agents, and **3 cases cannot
support any claim about them**. Auditing agent code needs project-level runs (an entry point,
plus the repository's own layout), and widening the sandbox mount to a repository is a decision
for Sri, with its own ADR.

## Results (frozen code)

| | A | B | C |
| --- | --- | --- | --- |
| INFLATED | 1 | 1 | 1 → **0** after verification (false positive, below) |
| TRUSTWORTHY | 0 | 2 | 2 |
| UNVERIFIABLE | 2 | 3 | 19 |

### Every INFLATED, verified by hand

| Group | Repository @ commit, path | Claimed → corrected | What happened | Verified? |
| --- | --- | --- | --- | --- |
| A | NovaVolunteer/week_8 @ ea6e040124, `hotel_cancellation_lab.ipynb` | ROC AUC 0.851 → 0.799 | `hotels.csv` holds 31,994 exact full-row copies (27% of 119,390 rows); a random split puts 36% of test rows' copies in training | **yes**. Caveat: the dataset has no booking ID, so some copies may be distinct identical bookings |
| B | raisul-labs/heart-disease-api @ bbe1b8323a, `train_model.ipynb` | accuracy **1.00 → 0.81** | the well-known `heart.csv`: 1,025 rows, about 302 unique; 98.5% of test rows are copies of training rows | **yes** |
| C | elenagutiv/DSPWP @ e764ca59e8, `Ch2.ipynb` | accuracy 0.78 → 0.30 | the model uses one 7-level feature (`EDUCATION`), so every row "matched" another by chance | **no: an edml false positive** |

For the hotel and heart cases, GROUP_SPLIT was also reported (CONFIRMED for heart, SUSPECTED for
hotel). Its entity columns (`oldpeak`, `adr`) are artifacts of the duplicates, not real
entities, so these cases are reported on DEDUPLICATE_THEN_SPLIT alone.

### Every TRUSTWORTHY, verified by hand

All four are correct, for these reasons:
- **Titanic:** a Pipeline, so preprocessing happens inside the split.
- **Student scores:** transformers are fitted before the split, but moving them into the folds
  measured 0.000.
- **Breast cancer:** min-max scaling over all rows, done with pandas arithmetic. edml cannot see
  that step (a known blind spot), but it cannot change a random forest.
- **Toyota:** fixed, hand-picked columns.

### UNVERIFIABLE reasons (24)

| Reason | Cases |
| --- | --- |
| The author's code fails as written: wrong columns, classes `[2 4]` passed where `[0 1]` was expected, `input()` prompts, an empty concat, a missing model file | 10 |
| Library API drift that both trace images miss (XGBoost 2's `early_stopping_rounds`, `squared=`, `best_params_` after a failed search) | 5 |
| A transformer move that could not be tested | 4 |
| The final fit could not be traced back to the training partition, or no split or claimed score was found | 4 |
| `%run Preprocessing.py`: a helper script the case builder did not copy (a harness gap) | 2 |
| Worker killed (out of memory) | 1 |
| The replay diverged from the claimed score | 2 |
| **edml bug: the 101 MB `train.csv` was left out of staging** | 1 |

(Some cases have two reasons, so the rows sum to more than 24.)

## Two edml bugs, fixed after the run (not counted above)

1. **Duplicate rows were "found" when the columns could not tell rows apart.**
   `_duplicates` hashed the model's input columns only, and with one 7-level feature every row
   matches. It now requires the columns to have more possible value combinations than there are
   rows (`_can_tell_rows_apart`). Heart-style copies are still caught. Tests:
   `test_rows_that_match_only_because_the_columns_cannot_tell_them_apart_are_not_copies`,
   `test_copies_are_still_found_when_low_cardinality_columns_sit_beside_a_continuous_one`.
   Post-fix re-audit of elenagutiv: **TRUSTWORTHY**, which is correct.
2. **Staging stopped at the first file over its budget**, so a script ran without the 101 MB
   `train.csv` beside it. Files over the budget are now linked to the read-only original.
   Test: `test_a_data_file_after_an_oversized_one_is_still_staged`. Post-fix re-audit of
   deveshpatwa: it runs, then is **UNVERIFIABLE**, because the replay diverged by 0.18.

Regression after both fixes, with both images rebuilt: unit + realworld 825 passed, golden 23,
Docker 29. The benchmark's 34 results are identical apart from their `seconds` fields.

## What this shows

- **The one pattern that inflated real scores here is duplicate rows across a random split.**
  It lives in the data, not the code, which is why ADR-030 and ADR-031's text scans could not see
  it. One case each in agent and recent human code; none (after verification) in 2019–22 code.
- Most real code is UNVERIFIABLE for reasons in the code itself, not in edml. 10 of the 24 fail
  as written.
- On agents specifically, this run is **too small to say anything**. The obstacle is that agent
  code is structured as projects, not single files.
