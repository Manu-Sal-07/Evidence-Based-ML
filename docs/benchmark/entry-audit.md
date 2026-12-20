# Entry-point audits of GitHub repositories, whole repository mounted (ADR-034)

Pre-registered in ADR-034 (`682d24b`), run 2026-12-20 with edml at `8e7da85`, 5 repeats, 4 cases in
parallel, every repository mounted as ADR-033's filtered snapshot (`--root`). Groups as in ADR-030:
**A** agent-marked, **B** recent unmarked, **C** pre-ChatGPT (2019–22). Repositories, commits and
paths only; no third-party code is committed.

## Screening: how many repositories hold a runnable pipeline at all

| | A agent | B recent | C 2019–22 |
|---|---:|---:|---:|
| distinct repositories | 220 | 225 | 219 |
| no entry-point candidate (no file that reads data, splits, fits and scores) | **149 (68%)** | 115 (51%) | 58 (26%) |
| over the 200 MB snapshot cap | 7 | 5 | 14 |
| entry point imports a library not in the image | 18 | 27 | 50 |
| entry point needs the network | 2 | 2 | 8 |
| **eligible** | **44** | **76** | **89** |
| drawn and audited (seed 34) | 40 | 40 | 40 |

The largest difference between the groups is here, before any audit. Two thirds of agent-marked
repositories contain no file that reads data, splits it, fits a model and scores it. They are
apps, APIs, libraries or templates with a model inside. The share is half in recent unmarked
repositories and a quarter in older ones. This matches ADR-032 (120/300 agent files read no data).

## Verdicts

| | A agent | B recent | C 2019–22 |
|---|---:|---:|---:|
| INFLATED (verified) | **1** | 0 | 0 |
| TRUSTWORTHY (verified) | 2 | 7 | 4 |
| UNVERIFIABLE | 37 | 33 | 36 |

**The verified INFLATED.** A, `lnbn1996/cns_nc` @ `941cade07c`,
`01_phanloai/python/doi_chieu_sklearn.py`:
- A decision tree on `98_data/hotel_bookings_clean.csv`, with a random 70/30 split.
- ROC AUC drops **0.852 → 0.781** when the data is deduplicated before the split (drop 0.072,
  95% interval 0.065–0.079, 5 repeats).
- 43.9% of validation rows are exact copies of training rows. The file has 32,246 rows that are
  identical across all 35 columns, so these are real duplicate records, not rows that only
  coincide on the 12 features used. Only 2.5% of feature-duplicate groups disagree on the label.
- It is the same dataset as ADR-032's verified agent case (NovaVolunteer, 0.851 → 0.799). It is
  one pattern on a popular dataset, not two independent ones.
- Its GROUP_SPLIT finding on `adr` stayed SUSPECTED (interval includes zero) and is not counted.

**TRUSTWORTHY, checked by hand.** All 13 are correct, with two caveats:
- In every one the split comes first, and preprocessing sits in a Pipeline or is fitted on the
  training partition only.
- B `yogendhurve/Machine-Learning` (`notebook/2. MODEL TRAINING.ipynb`) does fit its
  scaler/encoder on all rows before the split, a real leak in the code. edml measured it:
  moving the transformer into the training partition changes R² by −0.000, so the score is
  unaffected and TRUSTWORTHY is right. The pattern is present but does not inflate the score,
  which is the distinction a code scan cannot make.
- B `Ajitpatel1/most-important-ml-topic-practice` (Titanic) has a SUSPECTED duplicate finding:
  drop 0.051, interval −0.011 to 0.114, on about 180 validation rows. The "copies" are distinct
  passengers who share the selected features. TRUSTWORTHY here means no measurable inflation,
  with a wide interval.

**UNVERIFIABLE reasons** (first reason per case):

| | A | B | C |
|---|---:|---:|---:|
| data or a file not in the repository (`.gitignore`d, author's own disk path, trained model) | 7 | 16 | 24 |
| the code itself failed (wrong parameter, API drift) | 5 | 4 | 8 |
| no claimed score identified | 9 | 3 | 1 |
| score not traceable to the training partition / evaluation shape | 5 | 3 | 0 |
| a library imported from the repository's own modules is not in the image | 6 | 1 | 0 |
| package-relative imports (the file only runs as `python -m`) | 2 | 3 | 0 |
| no split or cross-validation call traced | 0 | 3 | 1 |
| read-only filesystem (writes a PNG beside itself) | 2 | 0 | 0 |
| replay diverged | 0 | 0 | 2 |
| a target-proxy ambiguity (removing `adoption_rate` lowers the score) | 1 | 0 | 0 |

## What it shows, and what it does not

- **Agent code is not leakier here.** There is 1 verified inflation in 40 agent repositories and
  none in 80 human ones. With 40 per group that is descriptive (ADR-034), not a difference. It
  agrees with ADR-030, ADR-031 and ADR-032: no agent excess.
- **Agent code is harder to audit**, and for structural reasons rather than leakage:
  - fewer agent repositories hold a pipeline at all (32% vs 49% vs 74%);
  - when they do, edml more often cannot find the claimed score (9 vs 3 vs 1). Why is not
    measured here; it is the first thing to read in those 9 cases.
- **Missing data stops fewer agent audits** (7 vs 16 vs 24). Why was not measured: it could be
  committed data, generated data, or simply fewer agent repositories reaching the read.
- **The real pattern is still duplicate rows across a random split**, as in ADR-032. Both
  verified agent cases are hotel bookings.

## Protocol deviation, recorded

- ADR-034 froze the code and said no fix mid-run. The first run (at `acfc688`) was stopped after
  17 of 120 audits, because two edml gaps, not the repositories, were deciding results:
  - a repository's own `app/` package shadowed edml (3 cases);
  - the analysis container could not import a class the repository defines (1 case).
  Both were fixed in `8e7da85` (ADR-033 amendment), and **all 120 were re-run** on the fixed code.
- The 17 pre-fix results are kept in `realworld/results/entry_audit/results_prefix/`. Of those 17:
  - one verdict changed: `shyamgunturi/...Titanic` `src/train.py`, from UNVERIFIABLE to
    TRUSTWORTHY, verified;
  - three changed only their reason;
  - the INFLATED case was INFLATED before the fix too.

Reproduce: `uv run python -m realworld.entry_audit build`, then `... run --workers 4` (needs
the `gh` CLI logged in and both trace images).
