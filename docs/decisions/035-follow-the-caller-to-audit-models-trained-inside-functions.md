# ADR-035: Follow the caller, to audit models trained inside functions

**Status:** Accepted · 2026-12-20 · Pre-registered: written and committed before any repository was
re-screened or audited for it. Sri, 2026-12-20: "our edml should check not only the pipeline,
we also need to check the models, because they are also one type of pipeline". Chosen option:
**follow callers**. Calling functions directly and scoring saved models were rejected for now.

## Context

ADR-034 required the whole pipeline in one file: it reads data, splits, fits and scores. That
rule missed how agent-written repositories are built.

- **Most of the excluded agent repositories train inside functions.** ADR-034 excluded 149 of
  220 agent repositories as having no candidate. In 107 of them, the file ADR-030 sampled fits
  a model inside a function or method: 61 of those also split and score there, and 46 fit only.
  The matching numbers are 74 of 115 for recent human repositories and 17 of 58 for 2019–22.
- **The rule also picked library modules that never train.** Among the 11 audited cases with
  "no claimed score", 7 entry points were library modules with no `__main__`, so running them
  trained nothing. Five of the seven are called from a notebook, a `__main__` script or a
  module chain in the same repository.
- **The other 3 of the 11 printed only `classification_report`.** That has been fixed separately
  in the hooks, which now record its accuracy row as `accuracy_score`.

## Decision

**The entry rule is replaced by `app.audit.entry_points.find_entry_points`.** It works
statically, with `ast` over the repository's own files, and imports or executes nothing.

- **Runnable files.** A file is runnable if it is a notebook, or a `.py` file with code outside
  imports, definitions and docstrings (a `__main__` block counts). Files under tests and virtual
  environments are skipped.
- **Reach.** A runnable file's reach is itself plus the repository files it imports, followed
  transitively. Imports are resolved from the root, from parent folders (for `src/` layouts) and
  relatively. A file beside the importer wins over one elsewhere.
- **Trains.** The file's own top-level code must either call `.fit` or call a name that trains.
  A name trains if it is a function, method or class in the reach whose body calls `.fit`, or
  calls another name that trains (followed to a fixpoint). Names are matched bare: a heuristic,
  stated here so it cannot be tuned later.
- **Evaluates on data.** The reach's code must contain an ML import, a split or CV call, a
  supervised metric (including `classification_report`) and a data read.
- **Order.** Entry points are ordered by ADR-034's rule: name prefix `train`, `main`,
  `pipeline`, `run`, `model`; then the shortest path; then alphabetical. The first is audited.
- **Endpoint-only training does not qualify.** If training is reached only from a web endpoint,
  or from nothing, the repository has no entry point. That count is reported.

**Population and draw:**
- The same repositories at the same commits as ADR-034 (220 A, 225 B, 219 C).
- Code files: every `.py` and `.ipynb` file of at most 2 MB, outside the snapshot's deny-list,
  up to 300 per repository (ADR-034's download cap).
- Eligibility is ADR-034's, applied to the entry point's **whole reach**:
  - the repository is at most 200 MB after the deny-list;
  - no third-party module missing from the images (the repository's own modules are not
    missing);
  - no network.
- 40 per group are drawn at random from the eligible repositories (seed 35).

**Run:**
- Fetch each repository at its commit and audit it with `--root`: 5 repeats, the real-notebook
  limits, 4 cases in parallel.
- The code is frozen at `HEAD` when the first audit starts.
- **This time no fix is made mid-run, and the run is never stopped for one.** ADR-034 broke that
  rule, and this ADR keeps it. Bugs are fixed afterwards, and the affected cases are re-run and
  reported separately.

**Verification:** every CONFIRMED finding and every TRUSTWORTHY verdict is checked by hand, as
in ADR-034.

**Report:**
- Per group: the counts of repositories with an entry point and of endpoint-only training, the
  eligible, drawn and audited counts, the verdicts, and the UNVERIFIABLE reasons.
- Every verified finding.
- How many entry points differ from ADR-034's.
- A vs B remains descriptive.

## Consequences

- `edml audit REPO_FOLDER --docker` now finds the entry point itself and says which file it
  chose, why, and which others exist. Users get the same rule the benchmark uses.
- Bare-name matching can follow a wrong name: a top-level `app.run()` matches a training method
  called `run`. The audit then finds no claimed score, which is UNVERIFIABLE, never a wrong
  verdict.
- Training only reachable from a web endpoint stays out of reach. Calling it would mean edml
  invents the call (arguments, order), which ADR-014 forbids. Sri chose not to do that for now.

## Result (2026-12-20, edml `4464559`, run to completion with no mid-run fix)

Full tables are in `docs/benchmark/caller-audit.md`.

- **Entry points.** A 105 of 220 repositories have one (ADR-034's rule found 64), B 136 of 225
  (105), C 145 of 219 (147).
- **How they train.** Agent entry points mostly train through a function call (79 of 105) and
  reach several files (78). 2019–22 code mostly fits at top level (129 of 145).
- **Verdicts, 40 per group.** INFLATED: A 1, B 1, C 0. TRUSTWORTHY: A 4, B 11, C 4. Audited
  repositories that reached a verdict, compared with ADR-034: A 3 → 5, B 7 → 12, C 4 → 4.
- **No new inflation.** Both INFLATED cases had already been verified (hotel bookings, heart.csv).
  All 19 TRUSTWORTHY verdicts are verified correct.
- **"No claimed score" fell** from A 9 / B 3 / C 1 to 2 / 2 / 2.
- **Follow-ups, recorded and not fixed:**
  - 1 repository's own `app.ml` collides with edml's `app` package;
  - 3 entry points need command-line arguments;
  - 5 use the network in ways the screen missed;
  - 3 need optional libraries the image lacks (`tabulate`, `openpyxl`, `fastparquet`).

## Amendment, 2026-12-20: three follow-ups fixed after the run

These were fixed after the run, so none of them changes the result above:

1. **Entry points that need command-line arguments** (3 cases). `EntryPoint.needs_arguments` is
   read from argparse positionals, `required=True` options, `click.argument` and `sys.argv[n]`.
   Such files are ranked after every file that runs on its own, and `edml audit FOLDER` never
   picks one. Among the 3 cases, `Sairam7010` now resolves to `rebuild.py`; the other two are
   refused with the missing arguments named.
2. **Optional pandas formats** (3 cases). `tabulate`, `openpyxl` and `fastparquet` are now pinned
   in both trace images.
3. **A repository's own `app` package** (1 case). `trace/repository_app.py` merges it with edml's
   instead of letting edml's win. For each edml package the repository also has (`app`,
   `app.ml`), the repository's folder goes first on `__path__`, and its `__init__.py` runs on
   first use. `app.audit` (the hooks) is never merged. This replaces ADR-033's recorded shortcut.
