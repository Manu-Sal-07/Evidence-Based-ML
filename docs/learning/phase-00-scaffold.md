# Phase 0 — Scaffold: learning notes

Interview-style Q&A from the repo-scaffold session (`pyproject.toml`, mypy config, uv
dependency groups). Format per `Claude.md` §11: Concept → Where it appears →
Interview answer → Common mistakes → Related questions.

---

## 1. Why does `strict = true` behave differently from its expanded flags inside a
   mypy per-module override?

**Where it appears:** `pyproject.toml`, `[[tool.mypy.overrides]]` for
`module = ["app.domain.*", "app.application.*"]` — the block lists ~10 explicit
flags (`disallow_untyped_defs`, `warn_return_any`, ...) instead of `strict = true`,
because the shorthand was empirically found to leak strictness into
`app.infrastructure`, a module the override didn't even list.

**Interview answer (say this out loud):**
mypy parses config in two separate passes. The first, global-options pass is
where `strict` gets expanded — it's a macro/alias, not a real `Options`
attribute, and that expansion logic only runs once, at that stage. The second
pass, per-module override merging, runs later and only understands literal
`Options` attributes; it has no access to the "expand this preset" step from
stage one. So `strict = true` inside an override section is a documented mypy
limitation — it's silently dropped, and the module falls back to whatever the
*global* config resolved to. Writing the ~10 flags explicitly works because
those are real attributes the merge pass actually applies per-module. The
general lesson: a config system with presets and a separate override/merge
system only composes correctly if preset expansion happens at (or after) the
same stage as the merge — here it doesn't.

**Common mistakes:**
- Assuming "shorthand" and "its expansion" are interchangeable anywhere they're used, without checking whether the consuming code re-expands the shorthand at the point of use.
- Not writing a test/verification for a config change that "looks obviously right" — the leak here was only caught by planting an error in both packages and checking mypy's actual output.

**Related questions:** What other mypy config keys are documented as
override-unsupported? How would you write an automated regression test that
catches this class of bug (a planted `no-untyped-def` in an unlisted module,
asserted to fail)?

**Session record:**
- *Question asked:* "In the bug we just hit — strict = true inside a per-module override leaked globally, but listing the same flags individually scoped correctly. Both are documented as 'the same thing.' Why do you think a preset behaves differently from its expanded flags when applied per-module? (Hint: think about the order two different stages of config-loading would have to happen in.)"
- *Answer given:* "strict = true is maintained at global level any configuration changes are affected globally, where as individual flags are stored as key-val pairs inside the module & applied only when they are evaluating."
- *Grade:* Partial credit. Correctly sensed `strict` acts like a global-level construct rather than a true per-module key, but didn't address the two-stage parsing order the hint pointed at (preset expansion vs. later override merge). Full mechanism given above.

### Follow-up (session 3): what global-strict actually costs at the edges

The session-2 answer was "make `strict = true` global, use overrides only to relax."
Correct — but relaxing under strict takes two different tools, and knowing which is
which is the actual interview content.

**Silencing the *library*.** For a third-party package that ships no stubs
(`docker`, `testcontainers`), the precise fix targets the library, not our module:

```toml
[[tool.mypy.overrides]]
module = ["docker.*", "testcontainers.*"]
ignore_missing_imports = true
```

This is better than relaxing `app.infrastructure` wholesale, because it keeps our own
code fully checked.

**But that alone is not enough under `strict = true`.** `ignore_missing_imports`
makes the library resolve to `Any`, and several strict flags fire specifically on
contact with `Any` — in *our* modules, not the library's:

- `warn_return_any` — returning a value derived from an untyped `docker` call from a
  function annotated `-> Container` is an error.
- `disallow_subclassing_any` — subclassing anything from an `Any` module is an error.
- `disallow_untyped_decorators` — decorating with a decorator from such a library is
  an error.

So a second, module-scoped relaxation for `app.infrastructure.*` is usually needed
too — and it closes the loop with entry 1 above: that relaxation **must be written as
individual flags**, because `strict = false` inside a per-module override is silently
dropped for exactly the same two-stage-parsing reason `strict = true` is.

**Accuracy note on this repo, today:** `testcontainers` is a dev dependency imported
only by `tests/`, and CI runs `mypy src/app`, so it is never type-checked at present.
The Docker SDK is not a dependency at all until the week-9 sandbox. Both are the right
examples for the *shape* of the problem, but neither produces an error in the current
tree.

**Session record (follow-up):**
- *Question asked:* Make the global-strict fix concrete — `app.infrastructure` can't be fully strict because testcontainers and the Docker SDK ship no stubs. What specific errors appear, and which flags would you relax, without relaxing them for `app.domain`?
- *Answer given:* "Mypy raises import-untyped (Cannot find implementation or library stub for module named 'testcontainers' / 'docker'). Set strict = true under [tool.mypy], and use targeted overrides: module = ["docker.*", "testcontainers.*"], ignore_missing_imports = true. app.domain remains protected by the global strict = true rule."
- *Grade:* Pass, and the choice to scope the override to the *libraries* rather than to `app.infrastructure` is sharper than the answer the question was fishing for. Missing: `ignore_missing_imports` is necessary but not sufficient under strict — `warn_return_any`, `disallow_subclassing_any` and `disallow_untyped_decorators` still fire in the modules that consume those `Any`-typed libraries, and the relaxation for those must use expanded individual flags for the same reason `strict` doesn't work in an override.

---

## 2. Why split `ruff`/`mypy`/`pytest`/`pre-commit`/`import-linter` into a `dev`
   dependency-group instead of `dependencies`?

**Where it appears:** `pyproject.toml`, `[dependency-groups] dev = [...]`,
separate from the top-level `dependencies` list (`sqlalchemy`, `alembic`,
`psycopg`).

**Interview answer (say this out loud):**
None of ruff/mypy/pytest/pre-commit are ever imported by `app/` code — they're
static-analysis- and test-time tools only, with zero functional role at
runtime. Keeping them in a separate `dependency-groups.dev` means a production
install (`uv sync --no-dev`) never pulls them in: smaller image, faster
builds/pulls, and a materially smaller attack surface — every extra package is
another thing that can carry a CVE or a compromised transitive dependency.
This is also the shape a later multi-stage Dockerfile follows: the build stage
installs the `dev` group to run lint/type-check/tests, the final stage runs
`uv sync --no-dev` so none of that tooling ships in the image that actually
runs.

**Common mistakes:**
- Naming the "why" (smaller/safer) without naming the mechanism that actually
  enforces it (`uv sync --no-dev` / `--only-group dev`) — a dependency-group by
  itself doesn't exclude anything unless the install command respects it.

**Related questions:** How would CI structure its install differently from a
production Docker build, given both need *some* dependency groups but not the
same ones?

**Session record:**
- *Question asked (reconstructed — original wording not recorded live):* Why split dev tools into a separate `dependency-groups.dev` instead of installing them with core `dependencies`?
- *Answer given:* "ensures that development tools are completely excluded from your production environment. production img's should be as lightweight as possible. by installing only core [proj] dependencies we can avoid unnecessary installation of 100's megabytes. every package installment is risk to cyber attacks so we should be aware."
- *Grade:* Pass. Correct on exclusion, image weight, and attack-surface reasoning. Missing: the enforcement mechanism (`uv sync --no-dev`) and the runtime-irrelevance angle (these tools are never imported by `app/`).

### Follow-up (session 3): which CI check catches a forgotten promotion? None of them

`pandas`/`numpy` sit in the `dev` group with a note to promote them to core
`dependencies` once `app/ml` imports them at runtime (week 4). Suppose nobody
promotes them.

**Every existing check passes, and for different reasons:**

| Check | Why it sails past |
|---|---|
| `ruff` | Lint and format only; it has no concept of a dependency manifest. |
| `mypy` | CI installs `--all-groups`, so pandas *is* importable and fully typed there. |
| `lint-imports` | Only knew about internal layering — an external package was not its business. |
| `pytest` | Same environment as mypy: pandas present, tests green. |
| integration job | Same again. Docker changes nothing about which Python packages are installed. |

The failure surfaces only when something runs `uv sync --no-dev` — a production image
build — and `import pandas` raises `ModuleNotFoundError` at startup. That job did not
exist in our CI, so the honest answer to "which of our checks catches this" is
**none**.

**What we did about it (this session).** Rather than only adding a slow
build-the-image job, we added a fourth import-linter contract that makes the rule
checkable in milliseconds:

```toml
[[tool.importlinter.contracts]]
name = "app/ must not import dev-only packages"
type = "forbidden"
source_modules = ["app"]
forbidden_modules = ["pandas", "numpy", "pytest", "testcontainers", "httpx"]
```

Verified by planting `import pandas` in `src/app/ml/` and watching it fail with the
offending file and line, then removing it. The nice property: promoting a package now
*requires* deleting a line from this list, which turns a silent omission into a
visible, reviewed diff. A production-image smoke test is still worth adding later —
it catches things this contract cannot, like a missing system library — but the cheap
check catches the common case first.

**Session record (follow-up):**
- *Question asked:* Week 4 lands the profiler in `app/ml` importing pandas and nobody promotes it out of the dev group. Which of our existing CI checks — ruff, mypy, lint-imports, pytest, the integration job — catch it, and which sail past? Why?
- *Answer given:* "PASS: ruff (style only); mypy (dev deps incl. pandas installed in dev CI env); import-linter (validates internal module layering, not package manifest inclusion); pytest (runs inside full uv sync dev environment). FAILS: production container image build / --no-dev smoke test job — uv sync --no-dev strips dev packages, importing app.ml crashes with ModuleNotFoundError."
- *Grade:* Pass on every piece of reasoning, including the correct per-check explanations. The one gap is the question's actual sting: the `--no-dev` job it names **does not exist in our CI**, so the correct answer to "which of our existing checks catches it" is *none of them* — the pipeline had zero coverage for this bug class. Recognising when the answer is "nothing here catches this" is the point; we then closed the gap with the import-linter contract above.

---

## 3. Why does `env.py` raise instead of falling back to a default `DATABASE_URL`?

**Where it appears:** `src/app/infrastructure/db/migrations/env.py` —
`database_url = os.environ.get("DATABASE_URL")`, then `if not database_url:
raise RuntimeError(...)` before `config.set_main_option("sqlalchemy.url", ...)`.
No fallback connection string exists anywhere in the file.

**Interview answer (say this out loud):**
A fallback like `os.environ.get("DATABASE_URL", "postgresql://localhost/postgres")`
doesn't fail — it *succeeds against the wrong target*. If some other Postgres
happens to be listening on `localhost:5432` (an unrelated project's Docker
container, a system-wide install), `alembic upgrade head` will connect,
apply real DDL, and write real rows into `alembic_version` — with no error,
no warning, everything looking like it worked. That's strictly worse than a
crash: a crash is loud and cheap (export the variable, rerun); a silent
success against the wrong database might not surface until someone notices
unexpected tables days later, and by then `alembic_version` on *both*
databases is lying about what's actually been migrated where. Our `env.py`
instead fails closed: no `DATABASE_URL` means an immediate `RuntimeError`,
before any connection is attempted, with a message pointing at
`.env.example`. General principle: for anything that mutates shared state,
prefer "fail loudly and immediately" over "silently do something
plausible-looking" — a default that quietly picks a target is a much more
dangerous kind of bug than one that just doesn't work.

**Common mistakes:**
- Answering only "why a hardcoded default is a bad idea" without stating
  what the code actually does today (raise immediately, pre-connection) —
  the mechanism, not just the motivation, is the interview answer.
- Assuming the failure mode of a bad default is "it errors" rather than "it
  might silently succeed against something else" — the second one is the
  actually dangerous case.

**Related questions:** Where else in this repo would a silent fallback be
more dangerous than a loud failure (hint: `model_key` allow-listing in §6 —
same "fail closed, never guess" shape)? How would you test that this
`RuntimeError` actually fires in CI, given CI always has `DATABASE_URL` set?

**Session record:**
- *Question asked:* "`env.py` raises `RuntimeError` if `DATABASE_URL` isn't set, instead of falling back to a default connection string. A teammate runs `uv run alembic upgrade head` on their laptop and forgot to export it. What happens, and why is that failure mode better than silently connecting to some default `localhost/postgres`?"
- *Answer given:* "A default fallback (e.g. `postgresql://localhost/postgres`) can silently execute migrations against the wrong database (such as a local dev DB, wrong schema, or unintended target), causing unintended schema mutations or data corruption."
- *Grade:* Partial credit. Correctly identified the danger of a fallback (wrong-target mutation), but didn't state what our actual code does (raises immediately, pre-connection, no fallback exists) — answered the "why" half, skipped the "what happens" half. Full answer above.

---

## 4. Redis restart mid-session, and why the job queue isn't in Redis

**Where it appears:** `docker-compose.yml` — the `redis` service has no
`volumes:` entry (postgres and minio both do), with a comment tying that
directly to ADR-004 ("nothing here is allowed to need persistence").

**Interview answer (say this out loud):**
A Redis restart drops whatever was only in memory: rate-limit counters and
cached reads. Both are designed to be lossy — losing them means a rate
limit window resets early or a cache read costs one extra query, never data
loss. That's exactly why ADR-004 put the job queue in Postgres instead of
Redis (Celery+Redis was the rejected option): if Redis held pending job
payloads and the container restarted mid-deployment or got OOM-killed,
every in-flight job vanishes with it, permanently. Postgres holds the queue
instead precisely so a crash is recoverable — `SELECT ... FOR UPDATE SKIP
LOCKED` against a durable table, not an in-memory structure. In local dev
this risk is invisible because the Redis container almost never restarts
mid-operation, which is exactly the trap: the failure mode is real, just
rare enough in dev to never get noticed until it happens in production
under real deploy/OOM pressure.

**Common mistakes:**
- Only describing "what gets lost" without connecting it to *why the
  architecture is shaped this way* — the point isn't "Redis restarts lose
  data," it's "that's precisely why nothing durable is allowed to live
  there."
- Assuming dev testing would have caught this — it wouldn't, because the
  restart-frequency gap between dev and production is the whole reason the
  bug is dangerous.

**Related questions:** ADR-004 says the rate limiter "fails closed on
expensive/auth endpoints, fails open on reads" when Redis is down entirely
— why different defaults for those two cases?

**Session record:**
- *Question asked:* "The `redis` service in `docker-compose.yml` has no volume — by design, per ADR-004. If someone restarts that container mid-session, what state is lost? Now suppose six months from now someone starts using Redis for something beyond rate-limit/cache without updating this file — what's a concrete way that could go wrong in production that wouldn't show up in dev?"
- *Answer given:* "transient data like active rate-limit tokens, session caches and volatile keys are lost. production failure mode: if someone uses redis for job queues, async task payloads or user sessions without persistence, container restarts (due to deployment, OOM kills) will permanently drop pending business data. in local dev, redis container restarts rarely mid-operation so the dev never experiences this issue. In project for durable queuing/querying we can use PostgreSQL."
- *Grade:* Pass. Correctly identified the lossy-by-design data, the concrete production failure (deploy/OOM restart dropping in-flight jobs), the dev/prod visibility gap, and landed on Postgres as the durable alternative — which is precisely ADR-004's actual decision. No correction needed.

---

## 5. False green vs. honest red in the golden-path acceptance test

**Where it appears:** `tests/acceptance/test_golden_path.py` — the import
`from app.api.main import create_app` is deliberately *not* wrapped in
`try/except ModuleNotFoundError`; a `pytest.fail(...)` with the remaining
roadmap sits directly below it, unconditionally.

**Interview answer (say this out loud):**
Today, neither design differs in output: the import fails, and whether it's
uncaught or caught-then-`pytest.fail`'d, the test reports `FAILED` with a
`ModuleNotFoundError`. The designs diverge the moment Phase 1 adds
`app.api.main` and the import starts *succeeding*. In the actual design (no
try/except), execution falls through to the `pytest.fail(...)` line
unconditionally — it isn't guarded by anything the import's success could
disable — so the test keeps reporting `FAILED`, now with a message telling
whoever's implementing Phase 1 exactly which phases are still missing. In
the try/except design, the only failure logic lives *inside* the except
block; once the import stops raising, that block simply never runs, and if
there's no other assertion in the function, it returns `None` and pytest
reports `PASSED` — a green result claiming the golden path works when only
an import succeeded and nothing about upload, profiling, leakage detection,
planning, approval or the Skeptic's verdict was ever exercised. The general
shape: a test's "you're not done yet" signal must not be attached to a
condition that the thing you're building will eventually make untrue.

**Common mistakes:**
- Bringing in `test_import_contracts.py` / import-linter here — that's a
  separate, already-passing test that checks the `domain/`-purity layering
  contract via `lint_imports()`. It has nothing to do with this question;
  this question is entirely about `test_golden_path.py`'s own control flow.
- Describing only the "today" behavior (identical for both designs) without
  working through what changes once the precondition (`app.api.main`
  existing) is no longer false.

**Related questions:** What's the equivalent bug in application code, not
test code — a piece of error-handling whose `except` branch is the *only*
place a check lives, so the check silently stops happening once the
exception stops firing?

**Session record:**
- *Question asked:* "The acceptance test's comment says 'a false green is worse than an honest red,' and deliberately skips a `try/except ModuleNotFoundError` around the import. Walk through exactly what `pytest`'s output would look like today, and then again right after Phase 1 adds `app.api.main`, for both designs — the one I wrote, and the try/except version. What's the practical difference?"
- *Answer given:* "No try/except: pytest fails with Failed showing ModuleNotFoundError — clear honest failure. try/except: catches the error, skips or swallows it and reports passed (false green). pytest o/p after phase1 (app.api.main added), both designs: evaluate import-linter contracts and report real pass/fail status. try/except makes broken paths and setup errors report as successful tests. our design ensures missing modules or broken imports trigger an immediate, unmissable build failure. so keep test_import_contracts.py strict to fail early when modules are missing or import rules are broken."
- *Grade:* Partial credit. First half (today's behavior, both designs) is exactly right. Second half is incorrect — brought in `test_import_contracts.py`/import-linter, an unrelated already-existing test, instead of working through what `test_golden_path.py` itself does post-Phase-1 for each design (one still fails with an updated message; the other silently passes). Full answer above.

---

## 6. The systemic fix for the mypy-override gap

**Where it appears:** `pyproject.toml` — `[tool.mypy]` carries only baseline
options; strictness lives entirely in `[[tool.mypy.overrides]]` scoped to
`app.domain.*`/`app.application.*`. A new module added anywhere else
defaults to non-strict unless someone remembers to add it to that list.

**Interview answer (say this out loud):**
The override list is an opt-in allowlist for strictness — anything not on
it silently gets the permissive global default, and nothing fails, warns,
or even shows up in a diff review to say so. The fix is to invert the
default: set the expanded strict flags (or `strict = true`, which *does*
expand correctly at the global `[tool.mypy]` level — the bug from Q1 in
this file was specifically about the override level, not global) directly
under `[tool.mypy]`, and use `[[tool.mypy.overrides]]` only to *relax*
specific rules for modules that need it (typically `infrastructure/`
touching loosely-typed third-party SDKs). Now a new module defaults to
strict the moment it's created — the failure mode changes from "silently
ungoverned until someone remembers" to "loudly over-strict until someone
deliberately relaxes it," which is the safer direction to be wrong in.

**Common mistakes:**
- Not noticing the asymmetry: an allowlist-of-strictness fails silently
  when incomplete; a denylist-of-relaxations fails loudly (as real mypy
  errors) when incomplete. That asymmetry is the whole argument.

**Related questions:** What's the cost of flipping to global-strict here —
which currently-non-strict modules (`api/`, `infrastructure/`) would need
explicit relaxations added, and is that more or less total config than
today's allowlist?

**Session record:**
- *Question asked:* "Suppose next month someone adds a new `app.ml` package and forgets to add it to the mypy override's module list, assuming 'strict is already the project standard, mypy will just apply it.' Six weeks later a type bug ships that strict mypy would have caught. Why did mypy silently let this happen, and what change would make this class of gap impossible to introduce silently — not just documented correctly this time?"
- *Answer given:* "[tool.mypy] had default/permissive settings globally, while strict rules were explicitly listed under overrides for app.domain.*/app.application.*. Adding app.ml left it out of the override list, defaulting it to non-strict checking. Fix: enable strict flags globally under [tool.mypy] and only use overrides to relax rules for untyped third-party packages."
- *Grade:* Pass. Correct mechanism and the right systemic fix — inverting the allowlist into a denylist-of-relaxations is exactly what closes this class of bug. No correction needed.

---

## 7. Why `alembic` lives in core `dependencies`, not the `dev` group

**Where it appears:** `pyproject.toml` — `alembic`, `sqlalchemy`, and
`psycopg` are all under top-level `dependencies`, deliberately separate
from `[dependency-groups] dev`, which holds `ruff`/`mypy`/`pytest`/
`pre-commit`/`import-linter` (and, from this session, `pandas`/`numpy` —
see `PROGRESS.md`, flagged as dev-only *until* `app/ml` needs them at
runtime).

**Interview answer (say this out loud):**
If `alembic` were in `dev` instead, a production image built with
`uv sync --no-dev` would install fine and pass CI — CI runs `uv sync`
(pulling every group, dev included) or `uv run pytest`, so `alembic` is
always present in that environment regardless of which group it's in. The
gap only appears at the one point that matters: the production container's
entrypoint running `alembic upgrade head` before starting FastAPI, which
would crash immediately with `ModuleNotFoundError: No module named
'alembic'` — in production, the first time that exact reduced-dependency
image actually runs. CI never catches it because CI never builds and runs
the `--no-dev` image; it only ever exercises the full-dependency
environment. The fix has two parts: keep migration tooling in core
`dependencies` (already true here), and add a CI step that actually builds
the production image and runs it with `--no-dev` — testing the artifact
you ship, not a superset of it.

**Common mistakes:**
- Testing only the dev-dependency environment in CI and assuming it proves
  the production image works — it proves the code works, not that the
  *shipped dependency set* is sufficient.

**Related questions:** What other production-only entrypoint commands
(besides `alembic upgrade head`) would need to appear in that `--no-dev`
CI step to catch a class of bug like this one?

**Session record:**
- *Question asked:* "Imagine a future Dockerfile's production stage runs `uv sync --no-dev`, and the container's entrypoint runs `alembic upgrade head` before starting FastAPI. Suppose someone had mistakenly put `alembic` in the `dev` dependency-group instead of `dependencies`. What breaks, when, and why would this failure show up in production rather than getting caught in CI?"
- *Answer given:* "In production, the container entrypoint runs alembic upgrade head and crashes with alembic: command not found or ModuleNotFoundError: No module named 'alembic'. CI misses it because CI jobs run uv sync (installing both production and dev groups) or uv run pytest, where alembic is present, but production builds run uv sync --no-dev, stripping dev dependencies. Fix: keep migration tools (alembic, sqlalchemy) in [project.dependencies] rather than [dependency-groups.dev]. Add a CI step that builds and tests the production image with --no-dev flags."
- *Grade:* Pass. Fully correct — right failure, right timing, right reason CI misses it, right two-part fix. No correction needed.
