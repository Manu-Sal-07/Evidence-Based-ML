# ADR-034: Audit the entry point of agent-written repositories, with the whole repository mounted

**Status:** Accepted · 2026-12-20 · Pre-registered: written and committed before any repository was
listed, cloned or audited for it. Sri, 2026-12-20: "make sure it also audits the agent-written
code."

## Context

ADR-032 could audit only 3 agent-marked files, because 120 of the 300 are modules that read no data:
`features.py` is called by `train.py`, which is the pipeline. ADR-033 measured that a whole-repo
mount alone fixes none of those 300, but it is the prerequisite for the real fix: **audit the
repository's entry point**, the file that imports those modules, reads the data, splits, fits and
scores, with the whole repository visible (`--root`, ADR-033).

## Decision

**Population:** the distinct repositories behind ADR-030's first 300 files per group (A
agent-marked, B recent unmarked, C pre-ChatGPT), each **at the commit ADR-030 sampled**. One
repository counts once, however many of its files were sampled.

**Entry-point candidates:** every `.py` or `.ipynb` file in the repository at that commit that:
- is outside tests, virtual environments and `site-packages` (ADR-030's `SKIP_PATH`);
- imports scikit-learn, XGBoost, LightGBM or CatBoost, and calls `.fit(`;
- has a split or cross-validation call and a supervised metric (`SPLITS` and `SUPERVISED_METRIC`
  in `realworld/discover.py`), so that edml has an evaluation to correct;
- reads data: any `_READ` match from `realworld/github_audit.py` (`read_*`, `np.load`,
  `loadtxt`), **literal or not**, because a config-driven path is exactly the case `--root` was
  built for.

**One entry point per repository, chosen by a fixed rule:**
1. Prefer a file whose name starts with `train`, `main`, `pipeline`, `run` or `model`, in that
   order.
2. Then prefer the shortest path.
3. Then alphabetical order.

**Eligible repository:**
- It has at least one candidate.
- Its files total at most 200 MB after ADR-033's deny-list (the snapshot cap), measured from the
  repository tree before any download.
- The entry point imports no third-party module that is missing from the trace images. Modules
  found in the repository are the repository's own code, not missing.
- The entry point needs no network (`NEEDS_NETWORK`).

**Draw:** if more than 40 repositories in a group are eligible, 40 are drawn at random (seed 34).

**Run:**
- Each repository is fetched at its commit (`git fetch --depth 1 origin <sha>`) into the ignored
  `realworld/cases/`, then audited with `--root` at that clone, 5 repeats, the real-notebook limits
  of `realworld/audit.py`, and 4 cases in parallel.
- The code is frozen at the commit that is `HEAD` when the first audit starts.
- No edml fix is made mid-run. Bugs found are fixed afterwards and the affected cases are
  reported separately (ADR-029, ADR-032).

**Verification:** every CONFIRMED finding and every TRUSTWORTHY verdict is checked by hand: (a) the
step named, (b) what the intervention changed, (c) like-for-like numbers.

**Report:** per group, the counts of eligible, drawn and audited repositories, the verdicts, the
UNVERIFIABLE reasons, and every verified finding with its drop and interval. **A vs B is the
comparison of interest.** With at most 40 per group it is descriptive, not a test.

## Consequences

- For the first time the agent group is measured on its **pipelines**, not on files picked by a
  commit search.
- The entry-point rule is a heuristic. A repository whose real pipeline is named `exp_3.py`
  while a `train_demo.py` exists is audited on the demo. The rule is fixed in advance, so it
  cannot be tuned to the result.
- Many repositories will need data that is not committed (`.gitignore`d `data/`, downloads from
  cloud storage). Those runs fail with FileNotFoundError and are reported as such. That share is
  itself a finding about how auditable agent projects are.
- Only code that the repository's owner committed runs, inside the sandbox, as with any user's
  code (ADR-016).

## Result (2026-12-20, edml `8e7da85`)

Full tables: `docs/benchmark/entry-audit.md`.

- **Eligible:** A 44 of 220 repositories, B 76 of 225, C 89 of 219. **68% of agent-marked
  repositories hold no file that reads data, splits, fits and scores** (B 51%, C 26%).
- **Verdicts, 40 per group:** INFLATED A 1, B 0, C 0. TRUSTWORTHY A 2, B 7, C 4. The rest are
  UNVERIFIABLE.
- **The one INFLATED is verified:** `lnbn1996/cns_nc`, hotel bookings, with duplicate records
  across a random split. ROC AUC 0.852 → 0.781 (interval 0.065–0.079). It is the same dataset as
  ADR-032's agent case.
- **All 13 TRUSTWORTHY verdicts are verified correct.** One of them scales the data before the
  split, and edml measured that it moves nothing.
- **No agent excess in leakage.** Agent repositories are less often auditable at all.
- **Deviation:** the frozen run was stopped after 17 cases for two edml gaps (ADR-033
  amendment), then all 120 were re-run on the fix. The pre-fix results are kept; one verdict
  changed (UNVERIFIABLE → TRUSTWORTHY).
