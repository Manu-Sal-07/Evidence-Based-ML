# Phase 25 — Jupyter magic, wheel packaging, Linux reproducibility

Audit MVP, Week 4, step 4. Model answers for the five end-of-session questions. Sri's own answers get appended
below each one when he gets to them; these are the reference answers, not his.

Sources: `src/app/audit/magic.py`, `tests/unit/test_audit_magic.py`, `pyproject.toml`, the Week 4 step 4 entry in
`PROGRESS.md`, `docs/security/threat-model.md` §95, `docs/learning/phase-03-uploads-storage.md`.

---

## Q1. Why does `%audit` with no path re-run the executed cells in a fresh process instead of inspecting the live kernel? What does that lose?

**Concept.** The audit's trust model (ADR-015, ADR-016) says user code runs only in the trace run, and the parent
never unpickles or trusts live state. A live kernel is the opposite: one long-lived process holding arbitrary
mutable state, which the audit would have to introspect in-process.

**Where it appears.** `audit_magic` in `src/app/audit/magic.py`. With no path it takes `shell.user_ns["In"]`
(minus the empty `In[0]`), passes it through `session_script`, writes `session.py` into a temp dir and calls the
same `run_audit` the CLI uses. `session_script` drops lines matching `_MAGIC_LINE` (`%`, `!`, `?`) and `_SELF`
(the `%audit` line, so it cannot audit itself). `--docker` swaps in `DockerTraceRunner` and `DockerAnalysisRunner`.

**Interview answer.** "I wanted one audit path, not two. The CLI traces a script in a fresh process, so the magic
writes the cells you already ran to a temp script and does the same. That keeps tracing deterministic and keeps
the user's live kernel out of the trust boundary. The cost is honesty about what it is: it re-executes the cells,
so slow or side-effecting cells run again, and it cannot see state that was never in a cell, such as a variable
you changed from the debugger or a cell you deleted after running it. The score also has to be printed or computed
as a metric the hooks can see, same as the CLI."

**What it loses (specific).**
- Anything slow or side-effecting runs a second time (downloads, writes, training).
- Interactive state never run as a cell is invisible.
- Magics and shell escapes are stripped, so a `%%time` or `!pip install` step silently does not happen. If a later
  cell depended on that, the replay fails and the audit says UNVERIFIABLE, which is the safe direction.
- Execution order is `In` order, which is what ran, and not the order cells appear on screen.

**Common mistakes.**
- Saying it "inspects the notebook state". It does not.
- Saying the `%audit` line is dropped for safety. It is dropped to prevent self-recursion; the safety comes from
  the fresh process.
- Forgetting `--docker`: without it the cells run as a local subprocess, so for code you did not write you need it.

**Related questions.** Why strip lines with a regex rather than parse the cell with IPython's input transformer?
(Not verified here whether the regex handles a magic inside a multi-line string; the test covers the common cases
only.) Why does the magic use `register_magic_function` rather than a `@magics_class`?

**Not verified / limits.** Tested against a real IPython shell in `test_the_magic_audits_the_cells_that_were_run_in_the_session`.
The plan wrote `%load_ext edml`; the real module is `app.audit.magic` until the package is renamed.

---

## Q2. Why does the wheel's dependency list include FastAPI, SQLAlchemy and boto3? Why was the fix deferred, and what would it look like?

**Concept.** A wheel's `Requires-Dist` is the project's one `[project].dependencies` list. The audit core and the
platform live in one distribution, so installing `edml` installs everything.

**Where it appears.** `pyproject.toml`: one `dependencies` list (sqlalchemy, alembic, psycopg, fastapi, ...), plus
`[project.scripts] edml = "app.edml:main"`. The wheel is 460 KB with 27 requirements. PROGRESS.md records this as
"Honest packaging note".

**Why deferred.** CLAUDE.md §10 freezes server-side changes and the platform's install path until the week-6 gate
(ADR-013). Moving dependencies changes what `uv sync` installs for the platform, which is exactly the frozen
surface. No requirement today needs a lean install; the gate decides whether the audit core is the product.

**The fix.** Put only what the audit core imports in `dependencies` (pydantic, typer, jinja2, langgraph, numpy,
pandas, scikit-learn, and so on), and move the platform's packages into optional extras, for example
`pip install edml[server]`. The existing import-linter contracts (audit core imports no database or adapters) are
what make this safe, because they already prove which modules the core touches.

**Interview answer.** "It's a deliberate, recorded shortcut. The audit core is already isolated by import-linter
contracts, so splitting `audit` from a `server` extra is mechanical, but it touches the platform's install path,
which was frozen until the decision gate. I'd do it before publishing to PyPI, since a user should not pull in a
database driver and an S3 client to audit a notebook."

**Common mistakes.**
- Claiming the wheel is "small" without the dependency caveat: 460 KB is the wheel, and the install is not small.
- Assuming the contracts alone make extras free: you still need to check `app.edml` and the CLI import paths.

**Related questions.** What breaks if `app.edml` imports an infrastructure adapter at module top level and that
adapter's package becomes an optional extra? Why is the LLM adapter injected from the composition root?

**Not verified.** Nothing was changed; no clean install was measured against a reduced dependency list.

---

## Q3. A clean Linux container reproduced the Windows scores. What does that establish, and what two things does it not?

**Concept.** Reproducibility across OS and install is evidence for portability, not for correctness.

**Where it appears.** PROGRESS.md Week 4 step 4: clean `python:3.12-slim` container, install plus audits of
`clean`, `fit_before_split` and `entity_overlap` in 125 s; numbers matched Windows to 4 decimals (corrected 0.6013
and 0.5716). A clean Windows venv took 22 s to install and 22 s to audit `clean`. Both are well under the plan's
5-minute exit check.

**It establishes.** The wheel installs without hidden local state, and that the engine's numbers do not depend on
the OS, the machine's installed packages or Windows-specific behaviour, for these three fixtures.

**It does not establish (any two of these).**
1. **That the findings are right.** Both machines could run the same wrong logic. Correctness comes from the
   golden fixtures' recorded truth and the reference-pipeline test, not from agreement across platforms.
2. **Coverage.** Three fixtures, one Python version and one set of resolved dependency versions. A different
   scikit-learn version could change numbers; real notebooks are far more varied than the fixtures.
3. **The CI gate on Linux.** The hard `audit-golden` gate has only been run on Windows plus this one container
   check, not yet in GitHub Actions.
4. **The "with an LLM" half of the exit check** was not run: Ollama has no model pulled.

**Interview answer.** "It shows the packaging and numerics are portable: same wheel, clean environment, same
results to four decimals. It doesn't show the audit is correct, since two platforms can agree on a wrong answer,
and it covers three fixtures on one Python and one dependency resolution. Correctness is what the benchmark in
Week 5 is for."

**Common mistakes.** Saying "it's verified on Linux" when only three audits ran; calling agreement "validation".

**Related questions.** Why does the reference-pipeline test use a measured tolerance of 0.035 rather than 0.005?
(Recorded in ADR-018: a 5-fold mean has real seed variance, sd about 0.025 per seed on `fit_before_split`.)

---

## Q4 (Phase 3). Why are dataset versions content-addressed and immutable?

**Concept.** Identify data by what it is (a hash of its bytes), and never modify a stored version. A new upload
creates a new version.

**Where it appears.** Phase 3: `dataset_versions` rows are content-addressed and append-only, with a streaming
single-pass upload that hashes while writing to MinIO (`_HashingLimitedReader`; see
`docs/learning/phase-03-uploads-storage.md`). The Phase 4 profile cache relies on it: the profile's underlying row
is immutable, so a Redis read-through cache needs no invalidation.

**Interview answer.** "Every result in this system, a profile, a plan, a metric, an evidence row, is a claim about
specific data. If a dataset version could change underneath, those claims would silently stop being true and
nothing would flag it. Addressing by content hash makes identity and content the same thing: same bytes, same
version, and if the bytes differ it is a different version. Immutability also removes the cache-invalidation
problem and lets uploads be deduplicated or verified. And hashing during the single streaming pass avoids a
time-of-check-to-time-of-use gap between hashing and uploading."

**Common mistakes.**
- Saying "for security" only. The main reason is that evidence must stay attached to the exact data it describes.
- Hashing in a second pass after upload, which reopens the TOCTOU window.

**Related questions.** What would break in the Skeptic's paired comparison if two executions used different
bytes under the same version id?

---

## Q5 (ADR-005 / threat-model §95). Why is mounting the Docker socket into the worker root-equivalent, and what is the closing condition?

**Concept.** Whoever can call the Docker API can ask the daemon (running as root on the host) to start any
container, including one with `--privileged` and the host filesystem bind-mounted. So the socket is a root
credential, whatever flags the sandboxed containers themselves use.

**Where it appears.** `docs/security/threat-model.md` §95. Mitigated: sandboxed containers have `--network=none`,
no socket mount, and no Docker SDK in the image (an import-linter contract plus `sandbox.Dockerfile` enforce it).
Not mitigated: the worker holds socket access, so a worker compromise is a host compromise. Accepted for V1
because the worker runs on the host rather than inside a container that falsely looks like a second boundary, its
inputs are rows and objects written after authentication, and nothing the sandbox produces is executed (results
are JSON parsed through Pydantic). The Phase 12 production compose does put the worker in a container with the
socket, which is why the closing condition matters.

**Closing condition.** A socket proxy between the worker and the daemon that allows only
`create/start/wait/logs/rm` and refuses `privileged`, `--pid=host` and host bind mounts. It is a deployment change,
not an application one.

**Interview answer.** "The Docker socket is an unauthenticated root API. A container with it mounted can start a
privileged container that mounts the host's `/`, so mounting it is giving that process root on the host. My
sandbox flags protect the host from the experiment, not from the thing that starts experiments. The fix is a
socket proxy that whitelists a few API calls and rejects privileged, host-PID and host bind mounts, so a
compromised worker can only start constrained containers."

**Common mistakes.**
- Saying `--cap-drop=ALL` on the sandbox fixes it. Those flags apply to the sandbox, not to the caller of the API.
- Saying the socket is read-only if mounted `:ro`. The mount mode does not restrict API calls.

**Related questions.** In the audit's `--docker` mode, which process holds the socket and what untrusted data does
it handle? Why is the audit trace image's `--network=none` not enough on its own?

**Not verified here.** The proxy has not been built; this note describes the recorded design, not a tested one.
