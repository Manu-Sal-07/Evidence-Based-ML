# ADR-022 — Notebooks that download their own data: pin it, do not rewrite them

**Status:** Implemented 2026-12-10. The staging mechanism works: `handson-ml3-03-classification` ran under `--network=none` with `.sklearn-data` staged into the tmpfs and the `fetch_openml('mnist_784')` call no longer raises `URLError: Temporary failure in name resolution`. **Corrected the same day, after checking the full notebooks rather than stopping at the fix:** all four `fetch_openml` cases were reclassified `self_contained` first; none of the four actually completes, and all four are reverted to `needs_network` in `notebooks.json`. `handson-ml3-03-classification`, `--learning-and-random-forests` and `-09-unsupervised-learning` each call `urlretrieve` later in the same notebook for an unrelated dataset or image (a Titanic/housing-style tarball, a spam corpus, Olivetti faces, a ladybug PNG) that this ADR deliberately does not pin — pinning every blog-tutorial download a notebook happens to make is scope creep, not a repeatable pattern like OpenML's cache. `-08-dimensionality-reduction` has no such second download and still dies with "the kernel died" (resource exhaustion) before completing. **Net real yield of this ADR so far: zero additional currently-auditable real notebooks** — the mechanism is proven and will pay off the day a fetch_openml-*only* notebook with a held-out evaluation turns up, but that notebook has not been found yet. The cache-key mismatch below (a real bug, fixed the same day) is left in as the record of what actually went wrong first.
**Supersedes nothing.** Extends ADR-014 (never rewrite user code) and ADR-017 (the trace image).

## The problem

Of 127 notebooks discovered from five public repositories, 19 have a held-out evaluation and a
supervised metric — the two things an audit needs. **Eleven of those nineteen are excluded for one
reason only: they fetch their data at run time**, and the trace container runs `--network=none`
(ADR-005). They are, by content, the best candidates in the sample: `handson-ml3`'s
classification, ensembles, dimensionality-reduction and unsupervised chapters among them.

This is not only a benchmark problem. The audit's whole claim is *same notebook, same image, same
numbers*. A notebook whose first cell downloads a dataset cannot satisfy that claim for anyone —
the file behind a URL is not a fixed input, and OpenML has renumbered datasets before. So
"we cannot audit a notebook that downloads its data" is a real product limitation, and
`--network=none` is the thing that makes it visible rather than the thing that causes it.

## What is and is not recoverable

The eleven split by *how* they fetch, and the split is sharp:

| Mechanism | Count | Recoverable without touching user code? |
| --- | --- | --- |
| `fetch_openml(...)` | 4 | **Yes.** It consults a local cache first and only downloads on a miss. |
| `read_csv("https://...")` | 4 | No. The URL is an argument in the user's own cell. |
| `urlretrieve(...)` | 3 | No. Same. |

`fetch_openml` is recoverable because scikit-learn already separates *where the data lives* from
*what the notebook asks for*: `get_data_home()` reads `SCIKIT_LEARN_DATA`. Pre-populating that
directory makes the notebook's own unmodified cell load a pinned local file.

The other seven are not recoverable, and **ADR-014 settles it**: rewriting a `read_csv` URL into a
local path is rewriting user code, which this project does not do — the fidelity replay exists
precisely because we do not trust ourselves to edit someone's pipeline and still call the result
theirs. They stay skipped, and `REPOS.md` records them as skipped rather than as audited.

## Options

1. **Give the container the network for the fetch, then take it away.** Rejected outright. The
   trust boundary is that a stranger's code never reaches the network; a window during which it
   does is not a smaller version of that, it is the absence of it.
2. **Prefetch outside the container, mount it read-only, point `SCIKIT_LEARN_DATA` at it.**
   The fetch happens in `realworld/fetch.py`, which already downloads and sha256-pins notebooks
   over plain HTTPS with a size cap. The dataset is pinned the same way the notebook is.
3. **Vendor the datasets into the repository.** Rejected: licence terms differ per dataset and
   this repository already refuses to redistribute even the notebooks (provenance by reference,
   hash-pinned). A dataset is no different.

**Decision: option 2.**

## The one non-obvious mechanic

`SCIKIT_LEARN_DATA` cannot point into `/input`. That mount is read-only, and `get_data_home()`
calls `makedirs(..., exist_ok=True)` **unconditionally** — before any notebook asks for data. So
pointing it at a read-only path raises `OSError` for *every* notebook, including the eight that
never touch OpenML. The failure would look like a broken image, which is the week-5 and week-6
pattern this project keeps paying for: a harness limitation arriving disguised as a result.

So: `SCIKIT_LEARN_DATA=/tmp/sklearn-data` (the writable tmpfs), and `container_entry` copies
`/input/.sklearn-data` into it **when that directory exists**. A no-op when nothing was pinned,
which is every audit today.

## What must be true before this is implemented

* The trace image is verified to carry matplotlib and seaborn (week 6's open item). Stacking a
  second unverified change on an unverified one is how this week produced two misdiagnoses.
* Each pinned dataset is recorded in `realworld/notebooks.json` with its own sha256 and source
  URL, so a reviewer can re-fetch the exact bytes behind a measurement.
* A test asserts the copy is a no-op when `/input/.sklearn-data` is absent, and that the mount
  stays `readonly` — the recovery must not be able to quietly relax ADR-005.

## Consequence for the gate

ADR-021 clause 3 needs three notebooks with a verified inflation. **Corrected 2026-12-10:**
the sample did not grow. All four notebooks this ADR targeted were run under the raised
resource limits and none completes — see "Real-notebook sweep" in `PROGRESS.md` for the same
date. The runnable sample stays at its prior size; clause 3 is still being judged on the same
notebooks as before this ADR. The mechanism remains worth keeping — it is correct and will pay
off the day a fetch_openml-*only* notebook with a held-out evaluation turns up — but it has not
yet moved clause 3 at all, and claiming otherwise here was the mistake this correction fixes.

## What actually went wrong first, and the fix

The first cache, built with `fetch_openml('mnist_784', version=1, ...)`, did not satisfy any
of the four real notebooks, all of which call `fetch_openml('mnist_784', as_frame=False)` with
**no version argument**. scikit-learn caches a versioned query (`version=1`) and the default,
unversioned "active" query (`status=active`) under different keys
(`data_version/1` vs `status/active`), so a cache built one way is invisible to a call made the
other way -- and the failure still presented as a plain network error, because the lookup falls
through to the network on any cache miss. Re-fetched with the exact call signature the
notebooks use; the fix is general (match the call, not a convention), not specific to this
dataset.

Two further things, found only by running the real container rather than reasoning about it:

* **The sandbox's 2048 MB default (ADR-005) is fixture-scale.** MNIST is 70000x784 floats
  (~440 MB) plus the trace hooks' own captured clones for the fidelity replay, and the first
  run died with "the kernel died" -- after reaching a claimed score, so it was memory, not the
  notebook. `realworld/audit.py` now raises the ceiling to 4096 MB for real notebooks only; the
  platform default, CPU and process limits are unchanged.
* **The 900s total-timeout default (ADR-005) is also fixture-scale.** The same notebook then
  ran to 904.5s and was cut off by the budget, not by anything wrong with it. Raised to 3600s
  for the same reason as memory: a real notebook training several classifiers over 70000 rows
  is doing more work than a fixture, not doing something wrong.

Both are scoped to `realworld/audit.py`'s own runner construction, not to `ml/training.py`'s
production default, and both are covered by `tests/realworld/test_audit_memory.py`.

## Amendment 2026-12-10: Kaggle's directory layout

A Kaggle notebook reads its data by absolute path (`/kaggle/input/<competition-or-dataset>/...`)
and writes to `/kaggle/working`. Same principle as the rest of this ADR -- pin the data beside
the notebook, never rewrite the code: a case ships its Kaggle sources under `.kaggle-input/`
next to the notebook, and the trace image links `/kaggle/input` to `/input/.kaggle-input`
(read in place, on the existing read-only mount) and `/kaggle/working` to the tmpfs. The links
are made at build time because the rootfs is read-only at run time; for every other case they
dangle and change nothing (`tests/integration/test_docker_kaggle_layout.py` checks both).

Found while doing it, and fixed: input staging copies files in sorted order under a 64 MB budget
and stops at the first file over it. Dotted data directories sort before the notebook, so a large
enough data directory left the notebook itself uncopied and the run fell back to the read-only
original. `.sklearn-data` escaped this only by being 15 MB, and was being copied twice (once by
staging, once by `_stage_sklearn_data`). Both data directories are now skipped by staging
(`container_entry.DATA_DIRNAMES`); the regression test was checked to fail on the old behaviour.

Competition data is not redistributable and is never committed: `realworld/cases/` is ignored.

## Amendment 2026-12-17: Kaggle's working directory

A Kaggle case (one with `.kaggle-input/` beside the notebook) now runs with Kaggle's own working
directory, `/kaggle/working` (physically `/tmp/kaggle-working`), and `/tmp/input` links to the
read-only data, so the older `../input/<source>/file.csv` form resolves exactly as it does on
Kaggle. Before this, 7 of the 16 notebooks in ADR-026's sample 2 failed with FileNotFoundError on
data they were given. Non-Kaggle cases are unchanged: they keep their staged directory, so a
sibling file read by relative path still works. The user's code is not touched (ADR-014).
Test: `test_relative_input_and_working_paths_resolve_as_on_kaggle`, failing before the change.
