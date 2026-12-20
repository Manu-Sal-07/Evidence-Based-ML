# ADR-032: Audit GitHub ML code with the data committed beside it

**Status:** Accepted · 2026-12-20 · Pre-registered: written and committed before any case was built
or audited.
**Result (2026-12-20):** 31 audited (A 3, B 6, C 22). Two verified INFLATED, both duplicate rows
across the split (A hotel bookings 0.851 → 0.799; B heart disease 1.00 → 0.81); C's one INFLATED
was an edml false positive, fixed. See [github-audit.md](../benchmark/github-audit.md).

## Context

ADR-030 and ADR-031 scanned 900 GitHub files as text. The leaks they could check by text are rare,
and no more common in agent-marked code. The ones that may matter most, temporal leakage above
all, have low precision by text, because whether a random split leaks depends on what the rows
*are*. Only a run can show that. Sri, 2026-12-20: audit real GitHub repositories with their data,
in parallel.

## Decision

**Population:** the same 900 files as ADR-030 (the first 300 per group A, B and C).

**Eligible:** a file is audited if all of the following hold. These are runnability rules only:
no leak pattern is used to choose files, so the result can say what is common.

1. **Its data is in the repository.**
   - It reads data through `read_csv`, `read_excel`, `read_parquet`, `read_json`, `read_table`,
     `read_pickle`, `np.load` or `np.loadtxt`, with a string literal path, at least once.
   - Every data read has a literal path. A file that also reads data through a variable or
     an f-string is excluded, because its data cannot be resolved without running it.
   - Every such path resolves to a file in the repository at the audited commit.
   - Every path stays inside the file's own directory: no `..`, no absolute paths. The sandbox
     mounts only the notebook's own directory (ADR-005). Widening that mount is a sandbox change,
     out of scope here. Files that fail this rule are counted, not hidden.
   - Each data file is at most 100 MB, and 200 MB in total.
2. **It needs no network:** the `NEEDS_NETWORK` rule in `realworld/discover.py`.
3. **It needs no library missing from the trace images:** `realworld/available.py`.
4. **It has an evaluation edml can correct:** a supervised metric, plus a split or
   cross-validation call (the `SPLITS` rule in `realworld/discover.py`).

If more than 40 files in a group are eligible, 40 are drawn at random (seed 32).

**Case layout:** the file and its data files, at their paths relative to the file's directory,
in a fresh folder under the ignored `realworld/cases/`. Nothing third-party is committed; results
record repository, commit and path.

**Run:**
- Frozen code: the commit that is `HEAD` when the first audit starts, recorded in the results.
- Each case uses `DockerEnvironments` with the real-notebook limits of `realworld/audit.py` and
  5 repeats.
- **4 cases run in parallel.** The Docker VM has 15.5 GB and each container is capped at 4 GB.
- No fix is made to edml mid-run. A harness bug found during the run is fixed afterwards and the
  affected cases are reported separately, as in ADR-029.

**Verification:** every CONFIRMED finding and every TRUSTWORTHY verdict is checked by hand, in
the code, against (a) the step the finding names, (b) what the intervention changed, and (c) that
the corrected number is the claimed number's like-for-like.

**Report:** per group, the verdict counts (INFLATED, TRUSTWORTHY, UNVERIFIABLE with its reasons),
the finding kinds, and the drops with their intervals. The comparison of interest is again A vs
B. With tens of cases per group it is descriptive, not a test.

## Consequences

- The result covers code whose author committed the data, which leans toward small datasets and
  student or portfolio projects. That holds for all three groups.
- `../data/x.csv`, the most common repository layout, is excluded by the mount. If the excluded
  share is large, a mount change is the next decision for Sri, with its own ADR.
- Running agent-written code here is not ADR-003's concern. These are users' committed files,
  audited exactly as `edml audit` treats any user's code (ADR-016), inside the same sandbox.

## Amendment 2026-12-20, after the first build and before any audit

The first build made only 23 cases (A 3, B 6, C 14). Two of its exclusion reasons were errors in
the harness, not facts about the code. No audit had run.

- **`__future__` was reported as a missing library.** The image probe in `realworld/available.py`
  dropped every module name starting with `_`, so `from __future__ import annotations` excluded
  about 75 files, most of them in group A. The probe now keeps `__future__`, and the listing has
  been regenerated.
- **The repository's own modules were counted as missing libraries** (`src`, `config`, `utils`).
  Rule 3 is about libraries. A module found in the repository *inside the file's directory* is
  now copied beside the code. One found above that directory is excluded as "repository code
  outside the file's directory", for the same mount reason as data.
- Eligibility, including the repository-tree checks, is now decided **before** the random draw,
  so a drawn case is no longer lost afterwards to a check that could have run first.
