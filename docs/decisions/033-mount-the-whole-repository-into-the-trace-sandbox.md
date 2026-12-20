# ADR-033: Mount the whole repository into the trace sandbox, as a filtered snapshot

**Status:** **Accepted** · 2026-12-20 · Proposed, then approved by Sri the same day ("build ADR-033
as written"). Built as written: `app/audit/trace/snapshot.py`, `DockerTraceRunner(root=...)`,
`container_entry.py --repository`, `edml audit --root`. One addition found while building:
`PYTHONPATH` puts the repository **after** the image's `/app`, so a repository with its own `app/`
package cannot shadow edml's hooks. The cost is that such a project cannot import its `app`.

## Problem

The trace container mounts **only the notebook's own directory**, read-only, at `/input`
(`docker_runner.py`: `source={target.parent}`). Real projects do not keep everything in one folder:

```
repo/
  data/raw.csv            <- notebooks/eda.ipynb reads "../data/raw.csv"
  src/features.py         <- notebooks/eda.ipynb does "from src.features import build"
  notebooks/eda.ipynb
  train.py                <- run from repo/, reads "data/raw.csv", imports src/
```

ADR-032 measured the cost on 900 GitHub files. **77 files were excluded only because their data
or code sat outside the file's folder** (B 16, C 61). Those are real pipelines that edml could
audit if it could see the repository.

## Intuition

Bring the sandbox's view of the files closer to the author's view: *the repository*, not one
folder. Keep everything the sandbox guarantees (no network, read-only input, non-root, no
capabilities, resource caps). The only new question is **what extra files user code can now
read**, and who can see them afterwards.

## What it does and does not buy — measured first

| Exclusion in ADR-032 | A agent | B human | C pre-ChatGPT | Fixed by this ADR? |
| --- | --- | --- | --- | --- |
| Data or code outside the file's directory | **0** | 16 | 61 | **yes** |
| Data read through a variable or config path | 44 | 68 | 37 | possibly. A config inside the repo becomes readable, but only a run can tell |
| Reads no data file (a module, not a pipeline) | 120 | 86 | 46 | **no**: needs an entry point |
| No split edml can recognise | 108 | 91 | 49 | no |

**For agent-written code, this ADR alone fixes 0 of 300 files.** Agent files are modules called
by a training script; auditing them needs **entry-point mode**: audit `train.py`, which imports
the modules, rather than the module file. Entry-point mode needs this mount, because `train.py`
imports `src/` and reads `data/`. It is a separate, smaller decision. It is listed under "Next",
not decided here.

## Requirements

1. A notebook or script can read any repository file by a path relative to its own location,
   and import the repository's own packages.
2. Everything ADR-005 guarantees still holds: `--network=none`, read-only input, read-only
   rootfs, uid 65534, `--cap-drop=ALL`, `no-new-privileges`, memory/CPU/pids/tmpfs caps.
3. **Secrets in the repository never enter the sandbox:** `.git/`, `.env`, private keys, cloud
   credentials.
4. **Nothing outside the repository enters the sandbox,** including through symlinks.
5. Bounded cost: a 5 GB repository with `node_modules/` must not be copied whole.
6. Opt-in and reversible. Today's behaviour stays the default until measured.

## Options

| | A. Bind-mount the repo root directly | **B. Mount a filtered snapshot of the repo** | C. Copy only the files static analysis finds |
| --- | --- | --- | --- |
| How | `source=<repo root>` instead of `target.parent` | the parent copies the repo into a temp dir, with an exclusion list, no symlinks and size caps, then mounts *that* read-only | extend ADR-032's resolver to `..` paths and repo-root imports |
| Secrets (req. 3) | **fails**: `.git/config` tokens, `.env` and keys are readable | excluded by name, before the container starts | never copied unless named |
| Escape via symlink (req. 4) | safe inside the container (links resolve in the container's namespace) | safe, provided the copy never follows links: **tested** | safe |
| Config- and variable-driven paths | works | works | **fails**, and this is the case that matters most |
| Cost | none | one copy per audit (disk and time), bounded by caps | small |
| Complexity | 1 line | about 60 lines plus tests | the resolver grows forever |

**Cost of B, honestly:**
- A deny-list can miss a secret with an unusual name (for example `my_token.txt`). An allow-list
  is not possible, because a project may need any file.
- A copy adds seconds per audit, and up to the cap in disk.

## Decision (proposed)

**B: a filtered, read-only snapshot of the repository, opt-in with `--root`.**

- `edml audit notebooks/eda.ipynb --root .` mounts the snapshot at `/input`.
  - The notebook runs with its working directory at `/input/<its relative directory>`, which is
    Jupyter's convention.
  - A `.py` entry runs from the repository root, the convention for `python train.py` and
    `python -m src.train`.
  - The repository root is on `PYTHONPATH`.
  - The working directory chosen is recorded in the result, never guessed silently.
- **Without `--root`, behaviour is unchanged:** the notebook's own directory.
- **Excluded from the snapshot (deny-list):**
  - version control and tooling: `.git/`, `.hg/`, `.svn/`;
  - secrets: `.env*`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `id_rsa*`, `id_ed25519*`, `.ssh/`,
    `.aws/`, `.azure/`, `.gcloud/`, `credentials*.json`, `*secret*`, `.netrc`, `.pypirc`,
    `.npmrc`;
  - bulk: `node_modules/`, `.venv/`, `venv/`, `__pycache__/`, `.ipynb_checkpoints/`.
- **Never follow symlinks** while copying; record each skipped link.
- **Caps:** 200 MB per snapshot, 20,000 files. Over a cap, the audit is UNVERIFIABLE with the
  reason, not a partial copy. Staging taught that lesson in ADR-032.
- **The snapshot lives in a temp dir owned by the parent,** deleted after the audit, and is
  never written into the repository.

## Architecture

```
parent (host, trusted code only)                       trace container (untrusted code)
-------------------------------------------------      ----------------------------------
repo/ --(copy: deny-list, no symlinks, caps)--> snap/   /input  <- snap/ (bind, read-only)
                                                        cwd = /input/notebooks  (or /input for .py)
                                                        PYTHONPATH=/input
                                                        --network=none, uid 65534, caps dropped
```

The parent only **copies bytes**. It never imports, executes or unpickles anything from the
repository, which keeps ADR-015 intact.

## Implementation sketch (after approval)

1. `app/audit/trace/snapshot.py`: `snapshot(root, out, deny, max_bytes, max_files)`, built on
   `os.walk(followlinks=False)` with explicit `is_symlink()` skips.
2. `DockerTraceRunner` and `DockerAnalysisRunner` take an optional `root`, mount `snap/` instead
   of `target.parent`, and pass `--target <relative path>`.
3. `container_entry.py`: working directory by file kind, plus `PYTHONPATH`. Staging keeps its
   budget and links (ADR-032).
4. `edml audit --root` in `cli.py`; `realworld/github_audit.py` uses the repo root for ADR-032's
   cases.

## Tests (each mitigation names its test, threat-model style)

- `test_snapshot_excludes_git_and_secret_files`: `.git/config`, `.env` and `id_rsa` are absent.
- `test_snapshot_never_follows_symlinks`: a link to a file outside the repo is not copied, and
  is recorded.
- `test_snapshot_over_cap_is_unverifiable_not_partial`.
- `test_notebook_reads_parent_data_and_imports_repo_package` (Docker): `../data/a.csv` and
  `from src.x import f` both work.
- `test_root_mount_is_still_read_only_and_offline` (Docker): a write to `/input` and a socket
  connect both fail.
- `test_without_root_the_mount_is_unchanged`.
- `test_notebook_stdout_never_reaches_the_llm`: pins what is true today (the LLM nodes get
  finding facts and column names only), because the repo's contents can now appear in stdout.

## Threat-model delta (`docs/security/threat-model.md`, to add on approval)

| STRIDE | Threat | Mitigation | Test |
| --- | --- | --- | --- |
| Information disclosure | user code reads a repo secret and prints it into the trace or report | deny-list snapshot; stdout never sent to the LLM; reports stay local | first and last tests above |
| Information disclosure | a symlink in the repo pulls a host file into the sandbox | the copy never follows links | `test_snapshot_never_follows_symlinks` |
| Denial of service | a huge repo exhausts disk or time before the run | file and byte caps; over a cap, UNVERIFIABLE | `test_snapshot_over_cap_is_unverifiable_not_partial` |

Residual risk: **a secret with an unrecognised name is readable by the user's own code.** That
code already runs with the user's trust (ADR-016), offline, and its output stays local. This is
recorded as accepted, not closed.

## Interview questions this decision should survive

- "Why not just bind-mount the repo?" Because `.git/config` and `.env` would be readable by
  untrusted code, and its stdout lands in a report. A snapshot lets the parent decide what
  enters.
- "A repo contains `data -> /etc` as a symlink. What happens?" With a bind mount, the link
  resolves inside the container's own filesystem, so the host's `/etc` is never reached. With a
  copy, the danger is the *parent* following the link and copying host files in. That is why the
  copy uses `followlinks=False` and has a test for it.
- "Why a deny-list when allow-lists are safer?" Because a project may legitimately need any
  file. The residual risk is named, not hidden.
- "Why does this not help with agent code?" Measured: agent files are modules. The fix is
  entry-point mode, which needs this mount first.

## CS-core connections

Mount namespaces and how symlinks resolve in them; the principle of least privilege as "least
data"; deny-list vs allow-list in security filters; bounded copying against resource exhaustion.

## Common mistakes this avoids

- Following symlinks when copying untrusted trees.
- Treating `.git/` as harmless (remote URLs can carry tokens).
- A partial copy that silently drops files (ADR-032's staging bug).
- Changing the default before the opt-in path is measured.

## Next, if approved

1. Build B behind `--root`, with the tests above, and add the threat-model rows.
2. Re-run ADR-032's 77 mount-excluded files with `--root`, as an amendment to ADR-032 or a new
   pre-registered ADR.
3. Decide entry-point mode separately: how to find `train.py` in an agent repo without guessing.
   It is the only path to measuring agent-written pipelines.

## Amendment, 2026-12-20: two gaps ADR-034's first run found

ADR-034's frozen run was stopped after 17 of 120 audits (kept in `results_prefix/`), because two
edml gaps, not the repositories, decided results:

1. **A repository's own `app/` shadowed edml.** `python -m` puts the working directory first on
   `sys.path`, before `PYTHONPATH`, so the ordering above did not cover it; 3 of 17 repos (a Flask
   or FastAPI `app/`) failed before the tracer started. Now `python -P` for the entry point and
   the script runner, and the kernel imports edml with the notebook's folder off `sys.path`.
2. **The analysis container could not import the repository's classes.** A captured estimator
   defined in the repository (`src/models.py`) is pickled by reference; unpickling it in the
   analysis container raised `ModuleNotFoundError`. It now gets a code-only copy (`.py` files,
   the same deny-list) read-only at `/repo`, with the target's folder, after `/app`.

Neither change widens what the sandbox allows: the copy is smaller than the trace's, and both
containers keep every limit. Tests: `test_a_repository_with_its_own_app_package_still_traces`,
`test_a_repository_defined_estimator_is_replayed` (both module layouts).
