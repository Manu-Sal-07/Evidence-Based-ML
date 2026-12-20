# Progress Log — Evidence-Driven ML

Lightweight build log: what was done and the exact commands used. Not teaching detail —
that lives in the session conversation, the ADRs, and `docs/learning/`. This file is for
"what state is the repo in and how did it get there."

---

## Week 0 — Scaffold — COMPLETE

Target (per `Claude.md` §12): module layout, `pyproject.toml`, import-linter contract,
`docker-compose.yml`, Alembic init, GitHub Actions CI, synthetic churn dataset with
planted temporal leakage, golden-path acceptance test (red on purpose until V1 is done).

- [X] **Git repo initialized**

  ```
  git init
  ```
- [X] **Module layout — src-layout skeleton**
  Created `src/app/{api/{routes,dependencies},application,domain,infrastructure,agents,ml,security,sandbox}`,
  `tests/{unit,integration,security,agents}`, `scripts/`, `.github/workflows/`, each with `__init__.py`
  where it's a Python package. Added `.gitignore`.

  ```
  git init
  mkdir -p src/app/api/routes src/app/api/dependencies src/app/application src/app/domain \
           src/app/infrastructure src/app/agents src/app/ml src/app/security src/app/sandbox \
           tests/unit tests/integration tests/security tests/agents scripts .github/workflows
  ```

  Decision: src-layout over flat-layout (prevents accidental cwd-based imports masking a
  broken package install). Verified: `python -c "import app"` from repo root correctly fails
  with `ModuleNotFoundError` (nothing installed yet — expected and desired at this point).
- [X] **`pyproject.toml` (uv, ruff, mypy, pytest, pre-commit)**

  ```
  uv sync
  uv run python -c "import app; print(app.__file__)"   # confirms editable install works
  uv run ruff check .
  uv run mypy src/app
  uv run pytest                                          # 0 collected, expected — no tests yet
  uv run pre-commit install
  ```

  Dependencies: `sqlalchemy`, `alembic`, `psycopg[binary]` (needed imminently for Alembic init,
  next step). Deliberately did NOT add `fastapi`/`uvicorn`/`pydantic` yet — those belong to
  Phase 1, not the scaffold.

  **Bug found and fixed during setup:** `[[tool.mypy.overrides]] strict = true` scoped to
  `app.domain.*`/`app.application.*` does **not** actually scope — verified empirically that it
  leaked `no-untyped-def` into `app.infrastructure`, a module the override pattern didn't even
  match. Fixed by expanding `strict` into its ~10 constituent flags explicitly in the override,
  which scopes correctly (re-verified with the same planted error in both packages before
  deleting the scratch files). Lesson: don't trust a shorthand preset inside a per-module
  override without checking — expand it.

  Also deliberately did **not** set `pytest.ini_options.pythonpath = ["src"]` — that would
  silently re-open the accidental-import problem src-layout exists to close.
- [X] **import-linter contract (enforces `domain/` purity in CI)**

  Added `[tool.importlinter]` to `pyproject.toml`: a `layers` contract for
  `api -> application -> domain` (dependencies point inward) and two
  `forbidden` contracts stopping `domain/` and `application/` from importing
  `app.infrastructure` or frameworks (`fastapi`, `sqlalchemy`, `alembic`,
  `psycopg`, `redis`) directly.

  ```
  uv run lint-imports
  ```

  Wired into `pytest` (`tests/unit/test_import_contracts.py`, calling
  import-linter's own `lint_imports()` entry point) and into
  `.pre-commit-config.yaml` as a new local hook — so a violation fails both
  the test suite and the commit, not just an occasionally-run CLI command.

  Verified the contract actually catches violations, not just that it runs:
  planted `import fastapi` in a scratch file under `src/app/domain/`, watched
  `pytest` fail with the exact broken-import line reported, then deleted the
  scratch file and re-confirmed green (`ruff check`, `mypy src/app`, `pytest`
  all pass).

  Note: `uv run pre-commit run import-linter --all-files` currently reports
  "no files to check" — expected, since nothing in the repo is committed yet
  (pre-commit resolves `--all-files` via `git ls-files`, which is empty pre-commit).
  Will re-verify once the initial commit lands.

  **Re-verified (see "Repository published" below).** The hooks ran for real on
  every commit of the initial import and passed — ruff, ruff-format, mypy and
  import-linter. On commits touching no `.py` files the local hooks correctly
  report "no files to check" (they declare `types: [python]`), which is the
  configured behaviour rather than a silent skip.

- [X] **`docker-compose.yml` (postgres, redis, minio)**

  Three services, each with a healthcheck: `postgres:16` (ADR-002), `redis:7-alpine`
  restricted to rate-limit/cache duty per ADR-004 (no volume — nothing here is
  allowed to need persistence), `minio/minio:latest` for dataset/artifact bytes
  (ADR-007). All config comes from env vars with dev-safe defaults; `.env.example`
  added alongside (`.env` itself stays gitignored).

  ```
  docker compose up -d
  docker compose ps   # all three reported (healthy)
  ```

  Docker Desktop wasn't running at session start — started it and polled
  `docker info` until the engine responded before bringing the stack up.
- [X] **Alembic init**

  ```
  uv run alembic init src/app/infrastructure/db/migrations
  ```

  Migrations live under `src/app/infrastructure/db/migrations` (an infra
  concern per the layering rule, not a bare root-level `alembic/`).
  `alembic.ini` carries no `sqlalchemy.url` — `env.py` now reads `DATABASE_URL`
  from the environment (the same variable the app itself will use once Phase 1
  adds a config module) and raises loudly if it's unset, rather than falling
  back to a placeholder connection string. Added a `ruff format` + `ruff check
  --fix` post-write hook so generated revision files meet the same lint bar as
  the rest of the codebase.

  `target_metadata = None` deliberately — no ORM models exist yet. Every
  migration up to and including the first real schema (Phase 1) is written by
  hand with explicit `op.*` calls; autogenerate only becomes usable once
  `infrastructure/db/models.py` exists.

  Verified against the running Postgres container: `alembic current` connects
  cleanly (no revisions yet, as expected), and a scratch `alembic revision`
  confirmed the ruff post-write hooks actually fire and fix real lint errors
  in the generated boilerplate (8 fixed) — then deleted that scratch revision,
  since it wasn't a real migration.

  ```
  cp .env.example .env
  export $(grep -v '^#' .env | grep '=' | xargs -d '\n')
  uv run alembic current
  ```

- [X] **GitHub Actions CI** (`.github/workflows/ci.yml`)

  One job on `ubuntu-latest`: `uv sync --locked --all-groups`, then
  `ruff check`, `ruff format --check`, `mypy src/app`, `lint-imports`,
  `pytest -q`, in that order (fail fast — lint before the slower steps).
  `concurrency` cancels a superseded run on the same PR/branch ref.

  No `integration`/`security` tests exist yet, so the workflow is a single
  job for now; the pytest step's comment records the plan to split
  testcontainers-backed integration tests into their own job once they exist,
  so a slow Docker-backed suite doesn't block fast lint failures from
  reporting.

  Not yet verified end-to-end (no GitHub remote configured for this repo, and
  `act` isn't installed locally) — every command the workflow runs was
  verified locally instead: `uv sync --locked --all-groups`,
  `ruff format --check .`, plus the ruff/mypy/import-linter/pytest checks
  already re-run after the Alembic step above. First real verification is the
  first push.

  **Now verified — see "Repository published" below.** The workflow was also
  restructured after week 1 into three jobs (lint+unit, acceptance,
  integration).

- [X] **Synthetic churn dataset with planted temporal leakage**
  (`scripts/generate_synthetic_churn_dataset.py`)

  The canonical worked example from `CONTEXT.md` §4/§27
  (`customer_churn.csv`, `churn_date` + `last_activity_date`), generated
  deterministically (fixed seed) with five planted, known issues so the
  Phase 6 leakage detectors have an answer key to be measured against
  instead of an eyeballed CSV:

  - **`LEAKAGE_TEMPORAL`** (the one finding code `data-model.md` §3.2 names
    explicitly) — for churned rows, `last_activity_date` is drawn 5-45 days
    *after* `churn_date`: information that couldn't be known at the
    prediction point.
  - Direct target leakage — `churn_status` restates `churn` under a
    different encoding with ~3% label noise.
  - Identifier leakage — `customer_id`'s earliest 20% (an early acquisition
    cohort) churns at a visibly higher rate, unrelated to any real feature.
  - ~12% missing values in `monthly_charges`, ~4% exact duplicate rows —
    both straight from the example warnings in `CONTEXT.md` §4.
  - Base churn rate tuned to ~18-22% (imbalanced), against a genuine
    legitimate signal (tenure, contract type, support tickets, charges) so
    the dataset isn't leakage-only noise.

  Every other planted-issue key besides `LEAKAGE_TEMPORAL` is this script's
  own descriptive label, not a decided detector code — flagged as such in
  the module docstring since Phase 6 may name them differently.

  `pandas`/`numpy` added to the `dev` dependency-group, not core
  `dependencies` — nothing in `app/` imports them yet; promote when
  `app/ml` does.

  Verified with a real unit test (`tests/unit/test_generate_synthetic_churn_dataset.py`,
  7 cases) asserting every planted property actually holds in the output,
  not just that the generator runs — determinism, the temporal-leak
  ordering, the target-leakage agreement rate, the identifier-cohort skew,
  the missing-value rate, the duplicate count.

  ```
  uv run python scripts/generate_synthetic_churn_dataset.py
  uv run pytest tests/unit/test_generate_synthetic_churn_dataset.py -q
  ```

- [X] **Golden-path acceptance test** (`tests/acceptance/test_golden_path.py`,
  red on purpose)

  Encodes `hld.md` §4 end to end as one test, `@pytest.mark.acceptance`.
  Deliberately red — `hld.md` §4 says so explicitly ("stays red until V1 is
  done") — and deliberately thin: only the two HTTP contracts `hld.md`
  already commits to verbatim (`POST .../datasets` → 202 PROFILING;
  `POST .../plans/{id}/approve` → 202) are named as real calls-to-be: the
  rest is written as a `pytest.fail(...)` message that is itself the spec
  (which table, which column, which finding code, which doc section) rather
  than 100+ lines of speculative code against endpoints nobody has reviewed
  (auth mechanism and an investigation-status GET route are both still
  undecided — `hld.md` §9).

  Deliberately **not** wrapped in `try/except ModuleNotFoundError`: the
  import must fail loudly today, and must keep failing (via the explicit
  `pytest.fail`) the moment `app.api.main` exists but the rest of this test
  still isn't written — a caught import error would let this test go
  silently green the instant Phase 1 lands, before any real behaviour is
  verified.

  Registered `acceptance` as a pytest marker (alongside `integration`,
  `security`). A bare `uv run pytest` still shows the one intentional
  failure — that's the point of the test.

  **Revised once the repo went public (Sri's call):** in CI the acceptance
  test now runs in its own job marked `continue-on-error: true`. It still
  runs on every push and its red is fully visible in the checks list; the
  flag only stops a known, deliberate failure from marking the whole run
  failed. Two reasons: a permanently red badge on a public repo reads as
  "broken project" to anyone skimming, and — the real engineering argument —
  if red is the normal state, nobody notices a *genuine* CI failure.
  When the golden path finally passes, deleting that one
  `continue-on-error` line turns it into a hard gate, and that deletion is
  the moment V1 is done.

  ```
  uv run pytest tests/acceptance -q   # 1 failed — expected
  uv run pytest -q                    # 1 failed, 8 passed — expected
  ```

---

## Week 1 — FastAPI app, config, logging, Postgres, error model, health — COMPLETE

Target (`00 scope and plan.md` row 1): FastAPI app, config, structured logging,
Postgres + Alembic, error model, health/readiness, test infra.
CS-core theme: HTTP semantics, connection pooling.

**Decision taken (Sri, this session): sync SQLAlchemy everywhere**, not async, not
hybrid. One repository implementation shared by `api` and `worker`; `def` endpoints
run in FastAPI's threadpool. Reasons: every library in the stack (pandas, sklearn,
Docker SDK, LangGraph's `PostgresSaver`) has a first-class sync path; the worker's
real work is blocking anyway; and a hybrid would mean writing every repository twice.
Accepted cost, stated rather than hidden: each in-flight request holds one of ~40
threads, so concurrent 100 MB uploads can saturate the pool. **Not measured yet** —
week 12 measures it; if it saturates, the fix is confined to the upload endpoint.

- [X] **Config** (`src/app/config.py`) — pydantic-settings, validated at startup.

  `database_url` has no default, deliberately (same fail-closed reasoning as the
  Alembic `env.py` in week 0). A `postgresql://` URL is normalised to
  `postgresql+psycopg://` (psycopg3 is the only driver we ship, and bare
  `postgresql://` makes SQLAlchemy reach for uninstalled psycopg2); anything that
  isn't Postgres is rejected outright, which makes "someone points the tests at
  SQLite" impossible rather than merely discouraged. Pool knobs are explicit
  because the ceiling is cluster-wide: every process holds up to
  `pool_size + max_overflow` connections against Postgres' shared `max_connections`.

- [X] **Error model** (`src/app/domain/errors.py`) — `AppError` + `NotFoundError`,
  `ConflictError`, `InvalidInputError`, `ServiceUnavailableError`.

  No HTTP status codes on the exceptions: `domain/` stays transport-agnostic and the
  mapping lives at the edge (`src/app/api/errors.py`). Authorization failures on
  another user's resource are specified to raise `NotFoundError`, not a permission
  error — a 403 confirms the row exists and turns an IDOR probe into an enumeration
  oracle. Auth/rate-limit error types deliberately deferred to the weeks that raise
  them (2 and 3).

- [X] **Structured logging** (`src/app/infrastructure/logging.py`) — structlog, JSON,
  correlation ID on a contextvar.

  stdlib loggers (uvicorn, SQLAlchemy, alembic) are routed through the same
  `ProcessorFormatter` pipeline — verified in the real process, where uvicorn's own
  startup lines come out as JSON. An inbound `X-Request-ID` is only reused if it
  matches `^[A-Za-z0-9._-]{1,64}$`; otherwise it's discarded and replaced, because an
  unvalidated one is a log-injection vector (newlines forging entries) and an
  unbounded-length one. uvicorn's access logger is silenced: our middleware already
  logs method/path/status/duration/correlation ID, so keeping both doubled log volume
  to say less.

- [X] **API edge** (`src/app/api/{main,errors,middleware}.py`) — app factory,
  one error envelope, pure-ASGI correlation middleware.

  `create_app()` factory rather than a module-level `app`, so tests build instances
  with different settings instead of patching globals. The correlation middleware is
  raw ASGI, not `BaseHTTPMiddleware`, because the latter re-wraps bodies in anyio
  streams and ADR-007 requires 100 MB uploads to stream with constant memory — the
  one middleware on every request must not be what buffers them. Unhandled exceptions
  return a generic 500 carrying only the correlation ID; the cause goes to the log.
  Docs/OpenAPI are disabled when `environment == "production"`.

- [X] **Postgres engine + pooling** (`src/app/infrastructure/db/engine.py`) —
  one `Engine` per process, created in the lifespan handler, disposed at shutdown.

  SQLAlchemy/psycopg exceptions are translated to `ServiceUnavailableError` here and
  never escape the adapter. `expire_on_commit=False` on the session factory so
  touching an attribute after commit doesn't silently emit another SELECT.

- [X] **Health/readiness** (`src/app/api/routes/health.py`) — `/healthz` liveness
  (checks nothing external), `/readyz` readiness (checks Postgres → 503 +
  `Retry-After`, per `hld.md` §6).

  Kept separate on purpose: pointing a liveness probe at a dependency check means a
  brief database blip restarts every API process at once.

  **Bug found by measurement, not review.** The readiness test took **130 seconds** —
  libpq waits indefinitely by default, so with Postgres unreachable `/readyz` hung
  well past any probe timeout while holding a threadpool thread. Added
  `connect_args={"connect_timeout": ...}` (default 5s); the same test now takes 5.1s.
  A regression guard asserting `elapsed < 20` is in `tests/unit/test_api_edge.py`.

- [X] **Alembic wired to app config + migration 0001**

  `env.py` now builds its engine from `get_settings()`, so `alembic upgrade head`
  picks up `.env` exactly like the app does (week 0 needed a manual `export`). The URL
  goes straight to `create_engine`, never through `config.set_main_option`, because
  alembic.ini is a configparser file and a `%` in a password would be eaten as
  interpolation syntax.

  **Second bug found by running the full suite in one process:** `fileConfig()`
  defaults to `disable_existing_loggers=True`, so running a migration in-process
  silently switched off application logging for the rest of the process. The logging
  tests passed alone and failed in the full run. Fixed with
  `disable_existing_loggers=False`.

  Migration 0001 contains only the shared `set_updated_at()` trigger function — every
  later table attaches a trigger to it, so the database maintains `updated_at`
  regardless of which code path (or psql session) did the UPDATE. Domain tables land
  in the week that uses them; 24 tables nothing queries can't be verified, only typed.

- [X] **Test infra** — testcontainers-backed Postgres (`tests/integration/conftest.py`),
  `integration` marker, CI split into a fast lint+unit job and a separate Docker-backed
  integration job.

  Migrations are tested in **both directions**, and the trigger is tested by asserting
  it actually changes a row rather than merely that the function exists.

  ```
  uv run pytest -q                     # 33 passed, 1 failed (the intentional acceptance test)
  uv run pytest -q -m integration      # 4 passed, against a real throwaway Postgres
  uv run uvicorn app.api.main:create_app --factory --port 8077
  curl -i localhost:8077/healthz       # 200, x-request-id header
  curl -i localhost:8077/readyz        # 200 {"status":"ready","checks":{"postgres":"ok"}}
  ```

  Note: the golden-path acceptance test has now moved from failing on the missing
  `app.api.main` import to failing on its explicit `pytest.fail` roadmap — which is
  exactly why it wasn't wrapped in `try/except`. Had it been, it would have gone
  silently green this week without a single golden-path step being implemented.

- [X] **Fourth import-linter contract: `app/` must not import dev-only packages**
  (added during the week-1 learning loop, prompted by a question about it)

  `pandas`/`numpy`/`pytest`/`testcontainers`/`httpx` are forbidden targets for
  anything under `app`. Before this, a package left in the `dev` group but imported at
  runtime passed *every* CI check — ruff has no concept of a manifest, and mypy,
  pytest and the integration job all run under `uv sync --all-groups` where the
  package is present. The failure surfaced only in a production image build, which we
  don't have a job for. Promoting a package now requires deleting a line from this
  list, so the promotion becomes a visible diff rather than a forgotten step.

  Verified it catches violations, not just that it runs: planted `import pandas` in
  `src/app/ml/`, watched `lint-imports` fail naming the file and line, removed it,
  confirmed green.

  ```
  uv run lint-imports    # Contracts: 4 kept, 0 broken
  ```

- [X] **Week-1 close-out audit** — three loose ends found and fixed:

  - **ADR-011 written** (`docs/decisions/011-sync-sqlalchemy.md`). The sync-vs-async
    decision was recorded only in this log and a line in `Claude.md`, but it is
    exactly the kind of expensive-to-reverse choice §5 says gets an ADR. Includes the
    "revisit when" trigger: a *measured* threadpool saturation under many concurrent
    long uploads — not connection-pool saturation, which is a different ceiling.
  - **`create_session_factory` deleted.** It was written during the engine work but
    is imported by nothing and covered by no test — dead code, and a §8 violation
    ("every component ships with its tests in the same session"). It comes back in
    week 3 alongside the first repository that needs it, with a test.
  - **Doc map corrected in `Claude.md`.** It pointed at `docs/Context.md` and
    `docs/00-scope-and-plan.md`; the real files are `CONTEXT.md` and
    `00 scope and plan.md` at the repo root. Files left where they are; the
    references now match reality.

  Known-and-deliberate deferrals, named so they aren't mistaken for oversights:
  pool-exhaustion behaviour on a real endpoint (there are no repositories yet — week
  3), the `worker` process entry point (week 8), and a production-image `--no-dev`
  smoke test (the new import-linter contract covers the common case cheaply).

---

## Repository published — first commits, remote, CI verified

Until this point the repo had **zero commits**: two sessions of work sitting
untracked. Two consequences that had been noted and left open above are now closed.

- [X] **Branch renamed `master` → `main`**

  ```
  git branch -m master main
  ```

  Not cosmetic: `.github/workflows/ci.yml` triggers on `push: branches: [main]`,
  so on `master` the workflow would have existed and never once run.

- [X] **Initial import as 7 conventional commits, split by concern**

  Reviewed before staging rather than after: confirmed `.env`, `data/generated/`
  and `.venv/` are all correctly ignored, and grepped every
  about-to-be-committed file for credential-shaped strings. Only hits were the
  documented local-dev defaults in `.env.example` and `docker-compose.yml`
  (`app` / `minioadmin`), which are placeholders by design.

  ```
  git add -A --dry-run                        # 66 files, reviewed
  git check-ignore -v .env data/generated/customer_churn.csv .venv/pyvenv.cfg
  git remote add origin https://github.com/Manu-Sal-07/Evidence-Based-ML.git
  git push -u origin main
  ```

  `chore:` tooling/infra/CI · `docs:` phase-0 spec + ADRs · `feat:` package
  skeleton + contracts · `feat(ml):` synthetic dataset · `test:` acceptance
  test · `feat(api):` week-1 foundation · `docs:` progress + learning notes.

- [X] **Pre-commit hooks executed for the first time — and passed.**
  Closes the open note in the week-0 import-linter entry.

- [X] **CI ran for the first time.** First run: `lint-and-test` ✅,
  `integration` ✅, `pytest (unit + acceptance)` ❌ — the intentional red.

  What it actually proved, beyond "the YAML is valid": ruff, mypy, all four
  import-linter contracts and 29 unit tests pass **on Linux**, so none of week 0
  or week 1 was Windows-only luck; and testcontainers successfully started a
  real Postgres on GitHub's runner, so the integration suite doesn't depend on
  a local Docker Desktop.

- [X] **CI restructured into three jobs** (Sri's call, once the repo was public)

  `lint-and-test` (`-m "not integration and not acceptance"`), `acceptance`
  (`continue-on-error: true`), `integration`. Rationale is recorded in the
  acceptance-test entry above; the short version is that a permanently red badge
  both misrepresents the project and trains everyone to ignore CI.

  Verified after pushing: overall run **success**, with the `acceptance` job
  still visibly failing in the checks list.

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 29 passed
  uv run pytest -q -m acceptance                             # 1 failed — expected
  ```

**Known gap:** the repo is public with no `README.md`, so its GitHub landing page
is blank. Week 12 plans a proper one (README + demo GIF); a stub may be worth it
sooner if the link is being shared.

---

## Week 2 — Auth, resource authorization, security tests — COMPLETE

Target (`00 scope and plan.md` row 2): auth, RBAC, resource authorization, security
tests (IDOR, expired/forged JWT). CS-core theme: security, hashing.

**Two decisions taken (Sri, this session):**

1. **Identity is loaded from the database on every request**, not read from JWT
   claims. The token proves identity only and deliberately carries no `role` or
   `is_active` claim. Cost: one indexed PK lookup per authenticated request, and auth
   is no longer "stateless". Benefit: revocation is immediate — proven by
   `test_deleted_user_loses_access_immediately`, where a still-unexpired token stops
   working the moment `is_active` flips. With claims-based auth that user would have
   kept full access for up to 15 minutes.
2. **Week 2 includes a minimal `projects` resource.** "Resource authorization" with no
   resource to guard is untestable — the same objection that deferred the session
   factory and the 24 unused tables. `projects.owner_id` is the root of the ownership
   tree every later check resolves against. Week 3 keeps datasets, upload, MinIO and
   rate limiting.

- [X] **UUIDv7** (`src/app/domain/ids.py`) — deferred from week 1, needed now.

  ~15 lines implementing RFC 9562 §5.7 rather than taking a dependency. Generated
  application-side because the ID is needed *before* the INSERT (storage URIs embed
  it, children are inserted with their parent in one transaction), and PG16 has no
  `uuidv7()` anyway. Documented limitation: no monotonic counter within a
  millisecond, which is what a library would buy and is irrelevant at our insert rate.
  Tested for version/variant bits, uniqueness, time-ordering, and that the embedded
  timestamp tracks wall-clock.

- [X] **argon2id passwords** (`src/app/security/passwords.py`)

  Memory-hard, so GPU cracking is expensive rather than merely slow. `verify_password`
  returns `False` for a corrupt hash rather than raising — a 500 there would be
  distinguishable from a wrong password. `verify_dummy_password()` exists purely to
  burn the same work factor on the no-such-user path, closing the timing oracle that
  otherwise turns login into a user-enumeration endpoint.

- [X] **Access tokens (JWT) and refresh tokens (opaque)** (`src/app/security/tokens.py`)

  HS256 with `algorithms=["HS256"]` pinned on every decode — a list of exactly one,
  which is the defence against both `alg: none` and algorithm confusion. Refresh
  tokens are *not* JWTs: 256 bits of entropy whose authority is a database row, so
  they can be revoked instantly. Stored SHA-256 hashed, not argon2 — machine-generated
  entropy has no dictionary to attack, so paying a memory-hard work factor on every
  refresh would be cost without benefit.

  `jwt_secret` has no default and a 32-char minimum: a fallback signing key means every
  deployment that forgot to set one shares a publicly-known secret.

- [X] **Migration 0002** — `users`, `refresh_tokens`, `projects`.

  Functional unique index on `lower(email)`; `role` as TEXT + CHECK; `token_hash` as
  BYTEA with a unique index; `projects (id, owner_id)` composite unique so later
  tables can carry a denormalised owner and have the database enforce agreement.
  `updated_at` triggers attached to the shared function from migration 0001.

- [X] **Layered wiring** — domain entities and ports, Postgres adapters, application
  services, API edge.

  `domain/entities.py` are frozen dataclasses, not ORM rows, so application logic is
  testable without a database and ORM behaviour cannot leak upward. Ports are
  `Protocol`s. `UnitOfWork` exists for one concrete reason: on reuse detection the
  family revocation must be **committed** while the request still fails — if the edge
  simply rolled back on exception, the attacker would trip the alarm and undo it in
  the same breath.

  `SqlAlchemyUnitOfWork.commit()` translates `IntegrityError` into `ConflictError`.
  Registration therefore does *not* check "does this email exist" first: that is a
  TOCTOU race two concurrent registrations lose. The unique index is the arbiter.

- [X] **Auth endpoints** — `POST /api/v1/auth/{register,login,refresh,logout}`,
  `GET /api/v1/auth/me`.

  Refresh token never appears in a response body: `httpOnly; Secure; SameSite=Lax`
  cookie scoped to `/api/v1/auth`, so the browser won't attach it to any other path.
  Logout is idempotent and always 204 — whether a session existed is not something an
  unauthenticated caller gets to learn.

- [X] **Projects resource + the structural IDOR defence**

  Every read goes through `ProjectService.get_owned_project`, which loads the row and
  checks its owner in one step, raising `NotFoundError` — never `403` — when the
  project is missing *or* foreign. A route cannot obtain a project without that check
  having happened. `CreateProjectRequest` has no `owner_id` field: ownership comes
  from the authenticated identity.

- [X] **Security test suite** — `tests/security/` is now real.

  `test_auth_tokens.py` (14): forged signature, `alg: none`, stripped signature,
  algorithm off the allow-list, expired, wrong audience, wrong issuer, missing claims,
  unparseable subject, garbage input, and that **all failure messages are identical**
  so no oracle exists. `test_idor.py` (8): foreign resource returns 404 and is
  byte-identical to a missing one, listings never leak, body-supplied `owner_id` is
  ignored, every route requires auth, deactivation is immediate.

  ```
  uv run pytest -q                 # 85 passed, 1 failed (the intentional acceptance test)
  uv run pytest -q -m security     # 22 passed
  ```

**Three bugs found by running things, not reading them:**

1. **Secure cookies aren't sent over http.** The refresh tests failed with 401 until
   the TestClient was pointed at `https://testserver`. Not a test artifact — the
   cookie policy was correct and the *test* was exercising a different one. Testing
   over http would have silently validated a weaker configuration than ships.
2. **A destructive test was destroying shared state.** `test_migrations.py` ends with
   `downgrade base`, dropping every table — and it shared the session-scoped
   container, so whatever ran afterwards found no schema. Passed in isolation, failed
   in the full suite. Migration tests now own their own container.
3. **The new required `jwt_secret` stopped `alembic upgrade` at boot** — which is the
   fail-closed config behaving exactly as designed, on its first real encounter with a
   missing value.

**Deliberately not built:** a `require_role` dependency. The `role` column and CHECK
exist, but no admin-only endpoint does, and a permission helper with no caller is a
pattern added to demonstrate knowledge — which §7 explicitly warns against. It lands
with the first endpoint that needs it.

---

## Week 3 — Datasets, upload validation, MinIO, checksums, rate limiting — COMPLETE

Target (`00 scope and plan.md` row 3): projects, datasets, upload validation, MinIO,
versions + checksums, rate limiting. CS-core theme: DBMS transactions; CN: TLS, uploads.

**Assumptions taken (stated rather than asked — all reversible):**

- **Uploads stay sync** (`def` + `UploadFile`), per ADR-011. Its revisit trigger is a
  *measured* threadpool saturation, and nothing has been measured — switching now
  would be exactly the unmeasured optimisation the ADR forbids. Honest cost: Starlette
  spools the multipart body to a temp file before the handler runs, so memory stays
  constant but bytes touch local disk on the way to MinIO.
- **`.csv` only — no `.gz`.** That *removes* the decompression-bomb vector
  (threat-model §89) rather than mitigating it. When compressed upload lands, the
  cap-during-decompression mitigation lands in the same change.
- **No CSV parsing this week.** §90 puts structural parsing inside the sandbox
  (week 9); `row_count`/`column_count` are filled by profiling (week 4). Week 3
  validates bytes and stores them.
- **boto3, not the `minio` package** — ADR-007 says S3-compatible in production.
- **Fixed-window rate limiting**, with the 2x-across-a-boundary burst named in the
  module docstring rather than papered over.

- [X] **Upload validation** (`src/app/security/upload_validation.py`)

  The awkward part, stated in the module docstring rather than implied: **CSV has no
  magic bytes.** There is no signature to allow-list, so the check is inverted — deny
  known signatures of other formats (zip, gzip, ELF, MZ, PDF, PNG, SQLite, and pickle
  protocols 2-5), plus reject any NUL byte in the head. That is genuinely weaker than
  an allow-list, and saying so is better than implying the check is stronger than it
  is. Validation runs on the **first chunk**, so a disguised binary costs one chunk,
  not 100 MB.

- [X] **Migration 0003** — `datasets`, `dataset_versions`.

  `dataset_versions` is immutable and content-addressed: `checksum_sha256` as BYTEA
  (32 raw bytes, and no chance of two hex encodings comparing unequal), `size_bytes`
  with a `CHECK > 0` so a zero-byte dataset is unrepresentable, and a unique index on
  `(dataset_id, version)` so two concurrent uploads racing for version N produce a
  constraint violation rather than two version 1s.

  **Bug caught before running it:** the first draft attached the shared
  `set_updated_at` trigger to `datasets`, which has no `updated_at` column — it would
  have raised on the first UPDATE. Comment left in the migration explaining why that
  table deliberately has no trigger.

- [X] **Object store** (`src/app/infrastructure/storage/object_store.py`)

  Single-pass streaming: `_HashingLimitedReader` wraps the stream so boto3's chunk
  reads are hashed, counted and size-checked *on the way past*. Reading twice — once
  to hash, once to upload — would double the I/O and open a gap where the bytes hashed
  aren't the bytes stored. The cap is enforced against the running total because
  `Content-Length` is a claim by the client, not a fact.

  `ensure_bucket()` runs at startup but its failure is caught and logged: object
  storage being down must not stop the process from starting, exactly like Postgres in
  week 1. Uploads 503 until it returns, which is a working error path rather than a
  crash-loop.

- [X] **Dataset upload** (`application/datasets.py`, `api/routes/datasets.py`)

  Order is deliberate: ownership → extension → first-chunk content → stream to storage
  → **one transaction** for both rows. Storage before the row on purpose: an object
  with no row is an orphan the reconciliation job sweeps (ADR-007 — "deleting the row
  is the source of truth"), whereas a row with no object is corruption a sweeper
  cannot fix.

  The storage key is built entirely from UUIDs we generated (§93), so a filename of
  `../../../etc/passwd.csv` is just a string in a column — asserted directly in
  `test_storage_key_never_contains_the_client_filename`.

  Returns `status: "STORED"`, not `PROFILING` as in `hld.md` §4.1 — the profiling job
  it would enqueue is week 8's queue.

- [X] **Rate limiting** (`infrastructure/redis/rate_limiter.py`, `api/dependencies/rate_limit.py`)

  Counter and TTL live inside a **Lua script**, because `INCR` then `EXPIRE` is two
  round-trips and a process dying between them leaves a key with no TTL — a counter
  that never resets and locks the caller out permanently. Redis runs a script to
  completion without interleaving, so the pair is atomic.

  The fail-open/fail-closed split is per endpoint class (`hld.md` §6), exposed as two
  explicit factories rather than a boolean parameter so the choice is visible in the
  route signature. Auth and upload endpoints fail **closed**; the fail-open path logs
  an alarm rather than passing silently.

- [X] **Security tests extended** — `test_upload_validation.py` (25),
  `test_rate_limits.py` (6), plus `test_dataset_upload.py` (8) against real MinIO.

  Real MinIO in a container, not moto or a fake: the upload path's risk lives in
  streaming, multipart and signature handling — exactly what a fake gets right by
  construction and therefore never tests.

  ```
  uv run pytest -q                 # 123 passed, 1 failed (the intentional acceptance test)
  uv run pytest -q -m security     # 33 passed
  ```

  Verified end to end against the running stack with the real 329 KB synthetic churn
  dataset: the checksum recorded in Postgres matched local `sha256sum` byte for byte,
  and a pickle upload was rejected with a precise message.

**Three test-isolation bugs, all found by running the full suite rather than a file:**

1. **MinIO objects leaked between tests.** Postgres was truncated but the bucket was
   not, so "nothing was written" assertions passed or failed depending on what ran
   before them.
2. **Tests were using the developer's Redis.** `app_settings` had no `redis_url`, so
   integration tests silently depended on — and polluted — the docker-compose
   instance. Now pointed at a containerized Redis.
3. **The rate limiter throttled the test suite.** Every test client shares one source
   IP, so the tenth auth request in the whole run started returning 429 and the
   failure landed in whichever test happened to run at that moment. Counters are now
   flushed per test, which keeps the limit realistic (10/min) rather than raising it
   to hide the behaviour.

**S3 credentials made required, no defaults** — the third application of the same rule
after `database_url` and `jwt_secret`. Shipping `minioadmin`/`minioadmin` as a default
is how a MinIO instance ends up in production still accepting them. Ruff's `S105`
flagged it; the fix was consistency, not a suppression.

**Applied last session's own answer:** boto3 ships no type stubs, so mypy needed an
override — scoped to `boto3.*`/`botocore.*`, the *libraries*, exactly as argued in the
week-2 learning loop, which keeps `app.infrastructure.storage` fully type-checked.

- [X] **Week-3 close-out: dataset versioning actually implemented**
  (prompted by a learning-loop question that turned out to be wrong)

  Grading the week-3 quiz exposed that `next_version_number()` was **never called**:
  `upload()` hard-coded `version_number = 1` and minted a fresh `dataset_id` every
  time, so two uploads could never collide. The port method, its implementation and
  the `(dataset_id, version)` unique index were all unused scaffolding — the exact
  "unverifiable because unused" problem that got `create_session_factory` deleted in
  week 1 — and "versions", an explicit week-3 deliverable, was not built.

  Fixed rather than deferred: `POST /api/v1/datasets/{dataset_id}/versions` adds a
  version to an existing dataset, calls `next_version_number()`, and writes to its own
  storage key so earlier versions are never overwritten (ADR-007: append-only is what
  keeps old evidence reproducible).

  The read is deliberately **unlocked**. Two concurrent uploads can compute the same
  number; the unique index arbitrates and the loser's commit raises `IntegrityError`,
  which the unit of work maps to a `ConflictError` naming the constraint → 409.
  Locking the dataset row instead would serialise every upload to it behind the
  slowest 100 MB transfer.

  Also from that quiz: `ensure_bucket()` is now gated on `environment == "local"`.
  In production the bucket is IaC's job and the app's credentials may legitimately
  lack `s3:CreateBucket` — an app creating its own bucket at boot is doing
  infrastructure's work with permissions it shouldn't hold. The test harness now
  provisions the bucket itself, which makes the test setup mirror production instead
  of relying on the app to bootstrap storage.

  ```
  uv run pytest -q    # 127 passed, 1 failed (the intentional acceptance test)
  ```

---

**Week-3 sign-off audit** — re-verified rather than assumed, since a checked box is
not evidence. Every plan row-3 deliverable exists and is exercised: projects, datasets,
upload validation, MinIO, versions, checksums, rate limiting.

```
uv run pytest -q -m "not integration and not acceptance"   # 86 passed
uv run pytest -q -m integration                            # 41 passed
uv run lint-imports                                        # 4 kept, 0 broken
uv run ruff check . ; uv run mypy src/app                  # clean, 45 files
```

**One real finding, carried into week 4:** `S3ObjectStore.get_bytes()` has **zero
callers and no test** — the same dead-code smell that got `create_session_factory`
deleted in week 1, missed here because the week-3 checklist only asked whether the
upload path worked. Worse than merely unused: it reads a whole object into memory with
`Body.read()`, directly contradicting the rule stated at the top of its own module
("never hold the whole object in memory"). If profiling had adopted it, a 100 MB
dataset would have become a 100 MB allocation per concurrent job. Week 4 needs to read
objects back, so it replaces `get_bytes` with a streaming `download_to_file()` rather
than giving a bad method its first caller.

---

## Week 4 — Deterministic profiling, findings model, caching — COMPLETE

Target (`00 scope and plan.md` row 4): deterministic profiling + findings model +
caching. CS-core theme: DBMS indexes, `EXPLAIN ANALYZE`.

**Two decisions taken (Sri, this session):**

1. **Parse untrusted CSVs in-process with hard caps; isolate in week 9.**
   `threat-model.md` §90 puts structural parsing inside the sandbox, which does not
   exist yet. The alternatives were to block week 4 entirely (weeks 5-8 all need real
   profiles to build against, so this reorders the plan) or to pull the sandbox
   forward (building the hardest thing first, with no executor to test it against).
   Caps now, with the residual risk written into the threat model as §90.1 rather than
   left implicit — an undocumented gap is indistinguishable from an oversight.
2. **Profile + structural findings only; every leakage code waits for week 5.**
   Week 4 emits findings that need no target column. This keeps `hld.md` §4.2's
   target-agnostic rule structural rather than a comment, and gives week 5 a clean
   boundary to build leakage detection against.

- [X] **The profiler** (`src/app/ml/profiling.py`) — pure, deterministic, no LLM.

  Three properties it is built around. **Target-agnostic**, enforced structurally:
  nothing in the module accepts a target parameter, and
  `test_profiling_takes_no_target_column_argument` fails the moment someone adds one.
  **Reproducible**, because a profile that changes between runs over identical bytes
  is not evidence — floats are rounded to a fixed precision so platform FP noise
  cannot alter a stored value, and every collection is sorted by an explicit total
  order (`value_counts` defines no order among ties, so two runs could otherwise
  disagree). **Bounded**, via `ParseLimits`.

  `NaN`/`Infinity` are normalised at the point they are produced: they are legal
  float64 and illegal JSON, so an all-null numeric column would otherwise turn into a
  failed job at the JSONB insert rather than a profile saying "all null".

- [X] **Migration 0004** — `dataset_profiles`, `dataset_findings`.

  `UNIQUE (dataset_version_id)` on profiles is the load-bearing constraint. It makes
  the week-8 job handler safely retryable — an at-least-once queue *will* deliver the
  same job twice — and it is what makes caching free (below). `severity` is TEXT +
  CHECK; `confidence` is `NUMERIC(3,2)` rather than a float, because 0.9 is not
  representable in binary floating point and a confidence is compared against
  thresholds and shown to a human.

  `dataset_findings_version_idx` is composite `(dataset_version_id, severity)` in that
  order: the panel filters by version and orders by severity, so leading with the
  equality column and following with the ordering column lets Postgres satisfy both
  from one index. The repository orders with an explicit `CASE`, not `ORDER BY
  severity` — alphabetically `critical` < `info` < `warning` puts info above warning,
  which is wrong and would be a silent bug.

- [X] **Profiling service** (`application/profiling.py`) — the week-8 job handler
  body, written a month early.

  Download → parse → **one transaction** writing the profile, the findings and the
  shape columns. Week 8's worker calls it unchanged and adds `UPDATE jobs SET
  status='COMPLETED'` to the transaction that is already there, which is the whole
  reason `hld.md` §4.2 keeps the queue in Postgres. Not scaffolding: it has two real
  callers today (`scripts/profile_dataset_version.py` and the integration tests).

  **No HTTP endpoint triggers it, and no dependency exists that could** — §6 forbids
  expensive work in a request, and the API exposes reads only.

- [X] **Caching** (`infrastructure/redis/profile_cache.py`) — and the point is what
  it does not contain.

  A dataset version is immutable and has at most one profile, which is never updated.
  So a cached entry **cannot go stale — there is no write path that could make it
  wrong, and therefore no invalidation logic to get wrong.** That is the data model
  doing the work upstream rather than TTLs and busting logic defending downstream. The
  TTL is a memory bound, not a correctness mechanism. Every failure degrades to a
  Postgres read, which is the opposite of the rate limiter's fail-closed choice — a
  cache that fails closed is an outage with extra steps.

  Findings are deliberately **not** cached: week 5's detectors add to them, so that
  list genuinely can change, and the honest answer is not to cache it rather than to
  cache it and hope.

- [X] **Streaming download** — `get_bytes()` deleted, `download_to_file()` added.

  The week-3 audit finding above. Profiling needs to read objects back, so the fix was
  to give the path a correct implementation rather than give a bad method its first
  caller.

- [X] **Fifth import-linter contract: `ml/` stays pure.**

  No `app.infrastructure`, `app.api`, `app.application`, fastapi, sqlalchemy, boto3 or
  redis. CLAUDE.md §6 calls `ml/` "pure, testable"; that is only true if enforced, and
  week 5's evaluation harness depends on it — running detectors over a labelled suite
  thousands of times is not viable if a detector can reach a database. Verified it
  catches violations, not just that it runs: planted `import sqlalchemy` under
  `src/app/ml/`, watched it fail naming the file and line, removed it, confirmed green.

- [X] **pandas/numpy promoted from `dev` to real dependencies** — the promotion week 1
  predicted, arriving on schedule. It required deleting a line from the
  "must not import dev-only packages" contract, which is exactly the visible diff that
  contract exists to force. Added `pandas-stubs` (dev) rather than a mypy
  `ignore_missing_imports` override: week 2's rule was "scope the override to the
  library, never to our module", and real stubs beat both by type-checking the pandas
  calls instead of silencing them.

- [X] **Tests** — 28 unit, 6 security, 11 integration.

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 119 passed
  uv run pytest -q -m integration                            # 52 passed
  uv run lint-imports                                        # 5 kept, 0 broken
  ```

**Two real bugs, both found by running things rather than reading them:**

1. **The cap check was itself the DoS.** `_check_column_count` originally used
   `pd.read_csv(path, nrows=0)` — "just read the header". On a 200,000-column header
   **that call did not return within 60 seconds**, because pandas still constructs an
   Index and a block manager per column. A check written to prevent a shape-based
   denial of service was performing one. Replaced with a byte-level scan of the header
   line (count separators, no parser involved) that rejects the same file in under a
   millisecond. `test_pathological_csv_rejected` now asserts the **elapsed time**, so
   the parser-based version cannot come back silently — the same pattern as week 1's
   `/readyz` regression guard.

2. **One planted defect was masking another.** The answer-key test against the week-0
   synthetic dataset failed: `customer_id` was not flagged as an identifier. Cause —
   the generator plants both a unique `customer_id` *and* ~4% exact duplicate rows,
   and the duplicates drag its distinct rate to 0.96, under the 0.99 threshold. A
   textbook identifier went undetected on a dataset built to contain one.

   Lowering the threshold would have been the wrong fix: it buys this one dataset at
   the cost of flagging genuine continuous measurements everywhere else. Duplicate
   rows are already their own finding, so the right change was the **denominator** —
   identifier detection now measures against deduplicated rows, exposed as a separate
   `identifier_rate` alongside `distinct_rate` because the two answer different
   questions. `test_duplicate_rows_do_not_mask_an_identifier_column` pins it.

   Worth noting *how* this was caught: not by review, and not by a test asserting the
   profiler "works", but by running it against a dataset whose defects were known in
   advance. That is the entire argument for week 5's evaluation suite, demonstrated a
   week early and at the profiler's expense.

**Verified end to end** against the running stack with the real 329 KB synthetic churn
dataset: upload → profile → HTTP read. 5,200 rows × 10 columns profiled in ~1.5 s;
three findings (`HIGH_MISSING_RATE critical` on `churn_date`, `DUPLICATE_ROWS`,
`SUSPECTED_IDENTIFIER` on `customer_id` at confidence exactly 0.9 — the NUMERIC
round-trip is correct); a second run returned `was_cached: true`; the Redis key
`profile:v1:<id>` was present; and a second user reading the **warm** cache still got
404, which is the IDOR that would only ever appear under load.

**Not measured, and not claimed:** the cache is not demonstrably faster yet. Cold read
0.234 s, warm read 0.210 s on a local stack — inside the noise. The reason is
structural and worth stating: authorization still costs three indexed reads
(version → dataset → project) that run *before* the cache is consulted and cannot be
skipped, so the cache removes one read out of four. It will matter for large profiles
where the saving is deserialisation rather than a row fetch, and week 12's benchmark is
where that gets measured. Calling it a performance win today would be exactly the
unmeasured claim §4.5 forbids.

**Known gap, deliberate:** nothing enqueues profiling automatically. The upload still
returns `status: "STORED"` rather than `PROFILING`, and a profile appears only when the
script or a test runs. That is week 8's queue, and `hld.md` §4.1 specifies the enqueue
as part of the upload transaction — an outbox for free.

**Week-4 close-out: the learning loop, and one improvement it produced.**
`docs/learning/phase-04-profiling.md` records the session's five questions and their
grading. Two answers were corrected: the `def` / `async def` routing rule was given
inverted (`def` runs in the threadpool, `async def` runs on the event loop — the
opposite of the intuitive reading), and the GIL reasoning was backwards. Pandas and
NumPy **release** the GIL inside their C routines, which is exactly what lets four
concurrent parses saturate four cores; if they held it, uploads would be slower but the
box would stay responsive. The limits also bind in a different order than assumed:
CPU saturates at ~4 concurrent parses, the DB pool (5 + 5) at ~10, and the threadpool
(~40) only at ~40 — so a fifth user's `/healthz` is CPU-starved, not queued.

Unlike week 3, the loop did **not** expose unbuilt work — but it did produce one real
improvement, deliberately deferred rather than built: `ProfileReadService._authorize`
resolves version → dataset → project as three separate round-trips. They are all
indexed primary-key lookups, so the cost is round-trips rather than query work, and a
single JOIN filtered by `owner_id` would return the same answer in one. Not done now,
for the reason §4.5 exists: it has not been measured, and the cache benchmark in week 12
is where both this and the cache's value get numbers. Recorded in
`docs/learning/phase-04-profiling.md` §2 so it is not lost, along with the note that
the *wrong* fix — caching the authorization decision — would reintroduce exactly the
staleness window week 2 closed by loading identity from the database every request.

---

## Week 5 — Leakage detection + the labelled evaluation suite — COMPLETE

Target (`00 scope and plan.md` row 5): leakage detection + **synthetic eval suite +
precision/recall report**. CS-core theme: statistics, evaluation.

**Two decisions taken (Sri, this session):**

1. **`ProblemSpec` built now, deterministically**, rather than waiting for week 6's
   Planner LLM. `hld.md`'s node table lists the guard on `understand_problem` as
   "Pydantic schema; target must exist in the profile" — a rule about columns and
   types, not about language. Building the type and its validation first means week 6
   adds only the model call, against a contract that already exists and is already
   tested. Building it *with* the LLM would mean designing validation under
   integration pressure, which is how validation ends up shaped around whatever the
   model happens to emit.
2. **CI gates on precision/recall at measured-minus-margin.** Measure the real
   baseline first, then set thresholds below it. Gating on aspirational numbers
   chosen up front leaves only two outcomes when the first run misses them — a
   permanently red build, or quietly lowering the bar — and week 0 already established
   what a permanently red CI does to everyone's attention.

- [X] **`ProblemSpec`** (`src/app/domain/problem_spec.py`) — the type the week-6 LLM
  must satisfy, and the deterministic half of `understand_problem`.

  Its value is entirely in what it rejects, and every rejection is a mistake a model
  could make while emitting perfectly well-formed JSON: a target that is not in the
  profile, a constant target, `binary_classification` on a column with three classes,
  a continuous column as a classification target, a non-date prediction cutoff. Each
  of those would otherwise produce a plausible-looking run and a worthless result —
  catching them before any compute is spent is the cheapest possible version of the
  whole value proposition.

  One detail worth keeping: the "target not found" message deliberately does **not**
  list the available columns. That string can reach an LLM retry prompt in week 6, and
  echoing a dataset's schema into a prompt is a prompt-injection surface created by an
  error message.

- [X] **Date inference** (`src/app/ml/columns.py`) — and a profiler bump to **1.1.0**.

  CSV has no types, so `pd.read_csv` returns `churn_date` as `object` and profiler
  1.0.0 labelled every date "categorical". Temporal leakage is *defined* by comparing
  one date against another, so the flagship finding was undetectable while the profile
  claimed the dataset contained no dates at all.

  Shared between the profiler and the detectors, so the two can never disagree about
  which columns are dates. Numeric columns are excluded explicitly: pandas will read an
  integer as nanoseconds since the epoch, which would turn `tenure_months` into a set
  of 1970 timestamps and make it a candidate prediction cutoff.

  This is exactly what `profiler_version` exists for — profiles written by 1.0.0 stay
  valid and re-derivable, and the evaluation harness can tell which version produced
  which result rather than silently mixing them.

- [X] **Mutual information** (`src/app/ml/association.py`) — implemented, not imported.

  **Why not correlation.** Pearson measures *linear* association between two numeric
  variables. It is undefined for a categorical feature and near zero for a perfect
  non-monotonic relationship — and the single most important leakage case, a
  categorical column restating the target under a different encoding, has no
  meaningful coefficient at all. A detector built on correlation misses the textbook
  example. Pinned by a test where the feature determines the target exactly and Pearson
  is 0.000.

  **Why not sklearn.** `mutual_info_classif` uses a kNN estimator that is
  **stochastic** — it takes a `random_state` — and a leakage score that changes between
  runs cannot be stored as evidence or compared across detector versions, which is the
  entire point of `detector_version` on a finding. sklearn arrives in week 9, where
  models genuinely need it.

  **The noise floor is the part that matters.** Mutual information estimated from
  finite samples is biased *upward*: two genuinely independent columns still score
  above zero, because random fluctuation in a contingency table looks like structure.
  So "is this score big" is not answerable by a constant — it depends on bin count and
  row count. `_estimator_bias` computes that floor analytically (the first-order
  Miller-Madow term, `(Bx-1)(By-1)/2n`), which turns "0.067 feels significant" into
  "0.067 is fifteen times the floor". That is the difference between a tuned magic
  number and a threshold that can be defended.

- [X] **Four detectors, in a registry** (`src/app/ml/leakage.py`)

  Each is a class with one method and `run_detectors` iterates a list, so adding a
  detector never means editing the runner — the same Open/Closed shape week 11's
  Skeptic check registry will use, kept deliberately consistent.

  | code | method | confidence |
  | --- | --- | --- |
  | `LEAKAGE_TEMPORAL` | dates after the prediction cutoff, per row | **1.0 — deterministic** |
  | `LEAKAGE_TARGET_DUPLICATE` | MI ≥ 0.70 with the target | capped at 0.99 |
  | `LEAKAGE_IDENTIFIER` | identifier column scoring above 3× its noise floor | capped at 0.85 |
  | `LEAKAGE_HIGH_ASSOCIATION` | MI in [0.30, 0.70) — advisory | capped at 0.60 |

  CONTEXT.md §27 requires the system to say "potential leakage, confidence 0.82" rather
  than "definitely leakage" *unless deterministic evidence exists*. That is encoded
  rather than left to prose: comparing two dates either finds rows from the future or
  does not, so the temporal detector alone reports 1.0. Every statistical detector caps
  below it, because a feature genuinely can be legitimately very predictive.

  **Detector order is significant**, and asserted by a test. Each detector sees the
  findings of those before it, so the advisory catch-all can stand down on a column a
  sharper detector already explained — otherwise a leaky date is reported twice, once
  as temporal leakage and once as "suspiciously predictive", which is true and useless.

  A detector that raises is deliberately **not** caught. A swallowed exception would
  surface as "no leakage found" — a clean bill of health produced by a crash, which is
  the single most dangerous wrong answer this system can give.

- [X] **The labelled suite** (`scripts/generate_leakage_suite.py`) — 13 datasets,
  **7 leaky and 6 clean**.

  The clean half is the part people skip, and it is what makes precision mean anything:
  a suite of only leaky datasets measures recall alone, and a detector answering
  "leakage" for every input would score 100%. The negatives include the genuinely hard
  cases — a strong *legitimate* feature, multiple date columns all legitimately before
  the cutoff, a unique-per-row text column, and a dataset with duplicate rows (a week-4
  structural finding, not leakage).

- [X] **Scoring and the CI gate** (`src/app/ml/evaluation.py`,
  `tests/unit/test_leakage_evaluation.py`)

  Scored **per code**, never blended: a single number would let the strong temporal
  detector hide a broken identifier detector. `score()` takes sets of `(code, column)`
  pairs and touches no pandas, so the arithmetic is unit-tested with literals — if the
  scorer were only exercised through the full pipeline, a bug in it would look exactly
  like a bug in a detector.

  Measured baseline, profiler 1.1.0 / detectors 1.0.0:

  ```
  code                          precision  recall     f1
  LEAKAGE_TEMPORAL                  1.000   1.000  1.000
  LEAKAGE_TARGET_DUPLICATE          1.000   1.000  1.000
  LEAKAGE_IDENTIFIER                1.000   1.000  1.000
  LEAKAGE_HIGH_ASSOCIATION          0.500   1.000  0.667
  ALL                               0.875   1.000  0.933
  ```

  **No planted leakage is missed** — recall 1.000 everywhere, asserted as its own test
  because the costs are asymmetric: a false negative is leakage that ships, a false
  positive is crying wolf. One further invariant is gated: a clean dataset may attract
  an `info` finding but never a `critical` one. Users learn which severities to
  believe, and a critical on a dataset with nothing wrong is what teaches them to
  believe none of them.

  ```
  uv run python scripts/evaluate_leakage_detectors.py
  ```

- [X] **A third bug, and the suite's own blind spot** — found by running the finished
  detectors against the *real* week-0 churn dataset rather than only against the suite.

  Two of its three planted defects were reported; the identifier leak was not. The
  cause was not the detector but the **suite**: its identifier ratio scored 20.6x the
  noise floor, every innocent identifier scored under 2x, and the real dataset sat at
  2.97x — right on the boundary, in a region the suite contained no example of. Sweeping
  the threshold from 2.0 to 3.0 changed *nothing* in the report, which is the signature
  of a suite that cannot answer the question being asked of it.

  Fixed by adding the missing case rather than by moving the number: a thirteenth
  dataset sized by measurement to score 3.0x, matching the real one. Only then was the
  threshold chosen — 2.5, the midpoint of a now-measured gap between the worst innocent
  identifier (1.96x) and the weakest genuine leak (2.97x), with margin on both sides.

  The general lesson, and the reason this is written down: **a labelled suite is only
  evidence where it has examples.** Picking 2.5 before adding that case would have
  produced the same number and none of the justification.

- [X] **Findings deletion scoped by detector family** — a data-loss bug caught by
  reasoning about the second writer.

  Week 4's `delete_findings(version_id)` cleared *every* finding for a version before
  writing. That was correct while profiling was the only writer. The moment leakage
  detection became a second writer against the same table, an unscoped delete would
  mean "run leakage detection" silently destroys the profiler's structural findings —
  and **no test of the leakage findings themselves would ever notice**. The port now
  takes `detector=`, and `test_a_leakage_run_does_not_destroy_the_profilers_findings`
  counts the structural rows before and after.

- [X] **No new API surface.** Leakage findings land in `dataset_findings` beside the
  structural ones with a different `detector`, so week 4's
  `GET /api/v1/dataset-versions/{id}/findings` already serves them. Adding a detector
  family adds rows, not endpoints.

- [X] **Tests** — 47 new unit, 8 integration.

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 182 passed
  uv run pytest -q -m integration                            # 60 passed
  uv run pytest -q -m acceptance                             # 1 failed — still red on purpose
  uv run lint-imports                                        # 5 kept, 0 broken
  ```

**Two real problems the first measurement exposed** — the suite paying for itself
immediately, exactly as `00 scope and plan.md` §3.4 predicted:

1. **Thresholds picked by taste were wrong in both directions.** The first run scored
   overall precision 0.750 and recall **0.500**. `LEAKAGE_TARGET_DUPLICATE` at 0.90
   missed a re-encoding carrying 3% label noise (it scores 0.78) — and real re-encodings
   are noisy, so the threshold was tuned for a case that barely occurs. Meanwhile
   `LEAKAGE_IDENTIFIER` at a flat 0.15 missed a genuine identifier leak scoring 0.067,
   because a cohort effect spread over quantile bins simply does not produce a large
   absolute MI. Replacing the flat identifier threshold with the noise-floor comparison
   is what fixed it, and it is a better answer than a smaller constant would have been:
   the right bar genuinely depends on dataset size.

2. **A column was being reported twice.** The one false positive in the first run was
   the advisory detector firing on a date column the temporal detector had already
   explained. Fixed by threading each detector's findings into the next detector's
   context — which made detector *ordering* load-bearing, so a test now asserts it.

**An honest limit, kept rather than tuned away.** `LEAKAGE_HIGH_ASSOCIATION` measures
precision 0.500 and it is not going higher with this method: the leaky feature in
`high_association_feature` scores MI 0.36 while the honest one in
`clean_strong_legitimate_feature` scores 0.50. **Mutual information alone cannot
separate those two**, and no threshold catches the first without flagging the second.
The temptation was to weaken the clean case until the number looked good. Instead the
detector's *claim* was lowered — `info` severity, confidence capped at 0.6, an
`advisory` flag in its detail — and the measured 0.500 is printed in the report rather
than buried in a blended score. The three sharp detectors carry the weight at 1.000 /
1.000. A detector whose precision you can state is worth more than one whose precision
you have arranged not to know.

**Deliberately not built:** duplicate leakage (train/test overlap). CONTEXT.md §27
names it, but it needs a train/test split, and splitting is the week-9 executor's job.
Exact duplicate *rows* are already a week-4 structural finding. Building a fake version
now — comparing a dataset against itself — would be a check that cannot fail.

**Week-5 close-out: the learning loop found a week-3 bug.**
`docs/learning/phase-05-leakage.md` records the session's five questions and their
grading — four clean, one instructive.

Question 4 asked what two concurrent uploads to
`POST /api/v1/datasets/{id}/versions` actually do. The database half of the answer was
right (unlocked read, both compute N+1, unique index arbitrates, loser gets 409) but it
assumed both requests write "under separate unique object keys". They did not, and
checking that assumption exposed a real defect shipped in week 3:

```python
version_number = self._datasets.next_version_number(dataset_id)
key = f"datasets/{project_id}/{dataset_id}/{version_number}/raw.csv"  # the bug
```

The key was derived from the version number — **precisely the value two racers agree
on**, since not locking is the whole point of that read. So both wrote to the same
object, S3 being last-write-wins, and the winning row committed a checksum describing
bytes that had already been overwritten. No constraint violated, nothing to sweep, and
"which exact bytes produced this number" silently answered wrong.

That is strictly worse than the failure `application/datasets.py` deliberately chose:
an orphaned object is sweepable, a missing object is loud, but a row pointing at the
*wrong* bytes is undetectable corruption of the provenance guarantee the product rests
on.

Fixed by keying the object on a UUID minted for that attempt rather than on the version
number, so two racers cannot collide and the loser's upload degrades to an ordinary
orphan. Applied to the first-upload path too — collision is impossible there today only
because `dataset_id` is freshly minted per call, and that safety is implicit rather
than stated.

`test_concurrent_versions_never_share_a_storage_key` pins it, and was **verified to fail
on the old code**: the buggy line was restored, the test went red, the fix was restored,
green. Two older tests asserted the key *shape* (`/1/raw.csv`, `/2/raw.csv`) and were
encoding the bug; they now assert the properties that actually matter — distinct keys,
both objects still present with their original bytes, and every path segment a UUID we
minted.

```
uv run pytest -q -m "not integration and not acceptance"   # 182 passed
uv run pytest -q -m integration                            # 61 passed
```

---

## Week 6 — Plan domain, PlanSpec, and the Planner — COMPLETE

Target (`00 scope and plan.md` row 6): plan domain (versions, immutability, approval) +
declarative experiment schema + Planner agent with validated structured output.
CS-core theme: OOP — strategy/factory.

**The week an LLM enters the system for the first time**, and everything here is built
around not trusting it with anything that matters.

**Two decisions taken (Sri, this session):**

1. **`LLMPort` plus a deterministic stub only.** ADR-010 wants a hosted provider primary
   with Ollama for dev/CI, but no API key is configured and no Ollama is running, so no
   real adapter could be exercised this session. Shipping one unverified is the pattern
   that got `create_session_factory` deleted in week 1. The port, the stub, and the full
   retry/validate/reprompt policy are real and tested; the provider call is the only
   substituted part, and ADR-010 already says no test hits a live model.
2. **The schema covers classification *and* regression** — Sri's call, overriding the
   narrower recommendation, and he was right: `ProblemSpec` has validated three task
   types since week 5, so a `PlanSpec` that only spoke binary classification would have
   contradicted a contract already shipped. The cost I flagged — breadth becoming
   untested paths — is neutralised by a coverage test rather than accepted: every enum
   value the schema accepts must resolve to a registry entry, every task type must have
   at least one model, one baseline and one imbalance-robust metric. Week 9 extends the
   same test to assert an executor exists per key.

- [X] **The model allow-list** (`src/app/domain/model_registry.py`) — why ADR-003 holds.

  That ADR's central consequence is one sentence: `model_key` is an allow-listed string
  resolved by a factory, **never** an importable path. So the registry is a literal
  dictionary and `resolve()` raises on a miss. No import, no `getattr`, no path parsing,
  no "try it and see" — for a string an LLM wrote.

  No estimators are constructed here. A `ModelSpec` is metadata, which keeps the entire
  planning path importable without scikit-learn and therefore unit-testable without a
  training dependency. Week 9's executor imports *from* here: the allow-list is the
  contract, the executor is the implementation.

- [X] **`PlanSpec`** (`src/app/domain/plan_spec.py`) — the security boundary.

  Pydantic v2 with `extra="forbid"`, which is the load-bearing setting: an LLM emitting
  a plausible-but-invented `"eval_code"` would otherwise have it **silently dropped**,
  and the plan a human approved would differ from the plan the model proposed. Forbidding
  extras turns that into a validation failure the reprompt path can show the model.

  Note what the schema cannot express: a file path, a module name, a callable, a code
  fragment. There is nowhere to put one. Hyperparameters carry bounds because
  `n_estimators: 100000` is valid JSON and a denial of service.

- [X] **`validate_plans`** (`src/app/domain/plan_validation.py`) — the deterministic node.

  Two validation layers, split deliberately: the schema checks what is answerable from
  the document alone, this checks the plan against *reality* — the profile, the problem
  spec, the leakage findings.

  The rule `hld.md` names: **random K-Fold on temporal data is rejected**, because a
  random split trains on rows that came after the rows it scores itself on, and the
  number it produces is inflated *and* looks excellent.

  The rule that matters most to the product: **a plan using a column with a critical
  leakage finding is rejected, not warned about.** This is where week 5 stops being a
  report and becomes a control. A warning someone can click past is not a control.

  Also blocked: accuracy as the primary metric on an imbalanced target — the most common
  way a tabular result is oversold, and fully determinable before anything runs.

- [X] **`LLMPort`** (`domain/llm.py`) and the stub (`infrastructure/llm/stub.py`)

  The port does two things deliberately *not*: it does not parse (so there is exactly
  one place where "the model said something" becomes "the system believes something"),
  and it does not retry (policy in an adapter gets implemented three slightly different
  ways). `system` and `user` are separate fields so CLAUDE.md §6's "dataset content is
  delimited data, never concatenated into instructions" is structural rather than a
  convention.

  The stub is scripted, not clever. A stub that produced realistic plans would make
  tests pass for reasons nobody chose; what is under test is the policy around the call.

- [X] **The Planner** (`src/app/agents/planner.py`) — **LLM**, and the prime directive
  in one file.

  Three deterministic gates between the model's output and anything the system believes:
  JSON parse → `PlanSpec` schema → `validate_plan_set`. **Reprompt once, then hard
  fail**, with the specific validation errors fed back — a retry without them is just a
  reroll. The bound is a literal `2` rather than a configurable, because a configurable
  retry budget is one someone sets to 10.

  Prompt-injection stance: column names are attacker-controlled, so they go inside a
  fenced block the system prompt declares untrusted, with the fence delimiter stripped
  from every value so it cannot be forged. But the real defence is that **nothing
  returned is trusted** — a successful injection can at most produce a plan, and a plan
  still has to survive the allow-list and the validator.

- [X] **Migration 0005** — `investigations`, `plans`, `plan_versions`, plus the
  immutability trigger.

  `data-model.md` on why immutability is a trigger and not an application check:
  "Application-level immutability protects you from your own code paths. A trigger
  protects you from your own code paths *plus* the migration script, the admin console,
  and the 2 a.m. `psql` session." The tests exercise it accordingly — with raw SQL,
  bypassing the service entirely.

  `revision_count <= 2` is the Skeptic's revision budget as a CHECK: an agent loop
  bounded only in Python is bounded only until a bug removes the bound.

  `investigations` is created minimal because `plans.investigation_id` points at it and
  plan versioning is untestable without one — the same reasoning that put a minimal
  `projects` table in week 2.

- [X] **Approval** (`application/plans.py`, `api/routes/plans.py`)

  `POST /api/v1/plans/{id}/approve`, which `hld.md` §4.1 names and the acceptance test
  has asserted since week 0. The path names a **version**, not a plan: approving "the
  plan" would be ambiguous the moment a revision exists, and ambiguity in an audit
  record is the one thing it cannot have. Approving twice is refused rather than
  silently rewriting `approved_at`.

  Returns **200**, not the 202 `hld.md` specifies. There is no job to accept yet;
  returning 202 for work nothing will do would be a lie the acceptance test would have
  to be written around. It becomes 202 in week 8, when approval genuinely enqueues.

  **No route generates plans.** `get_plan_service` wires the service with `planner=None`,
  so an HTTP request physically cannot start a planning run — the same structural
  approach week 4 used to keep profiling off the request path.

- [X] **Tests** — 67 new unit/agent, 16 integration.

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 249 passed
  uv run pytest -q -m integration                            # 77 passed
  uv run lint-imports                                        # 5 kept, 0 broken
  ```

**Three findings, none of them from reading the code:**

1. **A layering violation import-linter caught that review would not have.**
   `application/plans.py` imported the concrete `Planner`, which imports
   `infrastructure.logging` — so "application talks to infrastructure only through
   domain ports" broke on an *indirect* edge, two hops away and invisible in the import
   list of the file that caused it. Fixed with `domain/planning.py::PlannerPort`, which
   `agents.Planner` satisfies structurally.

   The same pass moved two modules inward. `domain/plan_spec.py` needed the model
   allow-list, and the obvious home for that looked like `ml/` — which would have made
   the innermost layer import an outer one. Both `model_registry` and `plan_validation`
   turned out to contain no ML at all (no pandas, no numpy, no arithmetic over a
   dataset): they are closed sets of identifiers and policy over dictionaries, which is
   a business rule in the same sense a status transition is. A sixth contract, **domain
   must not import `app.ml`**, now stops the tempting version coming back.

2. **The constraint `data-model.md` specifies would have erased the audit trail it
   exists to protect.** §3.3 writes plan approval as an equivalence —
   `CHECK ((status = 'APPROVED') = (approved_by IS NOT NULL))` — which also forces every
   *non*-APPROVED row to have a NULL approver. But `APPROVED -> SUPERSEDED` is the
   transition a revision uses to retire a plan, and under the equivalence that
   transition must null out `approved_by`, **deleting the record of who approved it**.

   Caught by `test_an_approved_plan_may_still_be_superseded` failing against a real
   Postgres. Replaced with two implications: "approved implies an approver" keeps the
   property that matters, "proposed or rejected implies no approver" stops an approval
   being fabricated, and SUPERSEDED is deliberately unconstrained because it is the one
   status reachable from either side. `data-model.md` §3.3 corrected with the reasoning.

3. **The profiler could not see class balance on the most common target encoding.**
   `hld.md` §4.2 lists "class balance" among what profiling reports, but profiler 1.1.0
   emitted `top_values` only for non-numeric columns — so a binary target coded as 0/1
   integers, which is how essentially every churn dataset encodes it, had no class
   distribution in its profile at all. Plan validation's "accuracy is not an honest
   primary metric on an imbalanced target" rule could therefore **never fire on the
   datasets it exists for**. Found by the test of that rule, not by review.

   Profiler bumped to **1.2.0**: numeric columns with few enough distinct values now
   also get value counts. A 0/1 label is a coded category in all but dtype.

**Deliberately not built:** the hosted and Ollama adapters (see decision 1), and plan
*revision* (`revise_plan` in the node table). Revision needs Skeptic findings to revise
against, and the Skeptic is week 11 — the `SUPERSEDED` transition and the
`revision_count` CHECK are in place for it, which is the part that had to exist first.

---

## Week 7 — LangGraph, the Postgres checkpointer, and the pause — COMPLETE

Target (`00 scope and plan.md` row 7): LangGraph skeleton, Postgres checkpointer,
HITL interrupt + resume across processes. CS-core theme: distributed — state,
serialization.

**`hld.md` §4.4 calls this the hardest part of V1**, and the reason is one sentence:
*the worker finishes and exits.* A pause that can last days cannot be a `sleep`, cannot
hold a connection, and cannot live in memory. The graph stops, writes itself to
Postgres, releases everything — and a **different process**, possibly a different
deployment, picks it up and continues.

**Two decisions taken (Sri, this session):**

1. **Alembic owns LangGraph's checkpointer tables; `setup()` never runs in production.**
   `PostgresSaver` will create its own four tables and track its own schema version.
   Migration `d3a71b8c05f2` copies that DDL instead, so "the schema is exactly what
   Alembic says" stays true, the app needs no `CREATE TABLE` privilege at runtime, and
   a LangGraph upgrade cannot silently rewrite the production schema at process start.
   Same argument that gated `ensure_bucket()` to local-only in week 3. The cost is real
   — the DDL is duplicated — so `test_checkpointer_schema_has_not_drifted` asserts the
   copy still matches the installed library, and a LangGraph upgrade fails a test
   rather than failing in production.
2. **Approval writes the plan and the execution; the queue stays in week 8.** `hld.md`
   §4.4 specifies approval as one transaction of three writes, the third being a
   `resume_investigation` job. Two of the three are here and commit together;
   `scripts/resume_investigation.py` stands in for the worker, exactly as
   `profile_dataset_version.py` did in week 4. The stand-in is not a simplification of
   the hard part — the hard part is that a second process can reconstruct a paused run
   from rows alone, and that is equally true whether a script or a worker calls it.

- [X] **The state object** (`src/app/agents/state.py`) — ADR-006's first consequence.

  A Pydantic model with `extra="forbid"` holding only scalars, UUIDs and small
  structures. No DataFrames, no sessions, no clients. That is not a framework quirk to
  work around: **anything in state that cannot survive a JSON round trip cannot survive
  the gap between the worker exiting and another process resuming.** The profile is not
  in state — it is a large immutable JSONB document one indexed lookup away, and a
  checkpoint is written on every super-step, so copying it in would multiply it by the
  number of steps in every run.

  `test_a_dataframe_cannot_be_put_into_state` is the guard that matters: a DataFrame in
  state works perfectly in every in-process test and fails only at a real cross-process
  resume, in production, on a checkpoint written a week earlier.

- [X] **The graph** (`src/app/agents/graph.py`, `nodes.py`) — `hld.md` §4.3, compiled.

  Four nodes plus the interrupt boundary: `understand_problem` (**LLM**, validation half
  wired), `investigate_dataset` (**DETERMINISTIC**), `generate_plans` (**LLM**, wrapping
  week 6's planner), `await_approval`, and `execute_plan` as the node the graph is
  interrupted *before*.

  Compiled with `interrupt_before=["execute_plan"]` rather than "after await_approval".
  Equivalent today; they diverge the moment week 11's `revise_plan` adds a second path
  into execution. Naming the node that **must not run without approval** keeps the guard
  attached to the thing being guarded rather than to one route that happens to reach it.

  Conditional edges route a failed node to END. Without them the graph carries a failure
  forward and produces a second, confusing failure in a node that never had valid
  inputs — and the checkpoint names the wrong culprit.

- [X] **The checkpointer** (`infrastructure/langgraph/checkpointer.py`)

  Its own small psycopg pool rather than the SQLAlchemy engine. The graph holds a
  checkpointer connection across a super-step while its nodes are simultaneously using
  repository sessions; one shared pool would let a graph run **deadlock against
  itself** by holding a connection while waiting for a second. Two small pools cannot.
  Stated cost: the process now holds `db_pool_size + db_max_overflow +
  checkpointer_pool_size` against the cluster-wide `max_connections` ceiling week 1
  warned about.

- [X] **Start and resume** (`agents/runner.py`, plus two scripts)

  `resume()` is `invoke(None, config=...)` — passing `None` means "do not seed state,
  load it from the checkpoint and carry on". That one call is what the week is built
  around, and it works only because every node re-fetches and nothing unserializable
  ever entered state. The approved plan and its execution are merged in with
  `update_state` before resuming, because they were created by the *approval*, which
  happened in the API process long after the checkpoint was written — the handoff §4.4
  describes.

- [X] **Migration 0006** — the checkpointer tables and `executions`.

  `executions.idempotency_key` is `execute:{plan_version_id}` with a unique index:
  approving the same version twice collides rather than producing a second run. Week 8's
  queue redelivers jobs, and that index is what makes redelivery harmless.
  `executions.project_id` is the first denormalised owner in the schema —
  `data-model.md` labels it an authz shortcut, and week 4's notes flagged the four-hop
  ownership walk as the thing it fixes.

- [X] **Sixth import-linter contract: LangGraph stays inside `agents/`.**
  Verified it catches violations: planted `import langgraph` under `application/`,
  watched it break, removed it, confirmed green.

- [X] **Tests** — 8 unit, 16 integration.

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 257 passed
  uv run pytest -q -m integration                            # 93 passed
  uv run lint-imports                                        # 6 kept, 0 broken
  ```

  The one that decides the week is
  `test_a_separate_operating_system_process_can_resume_the_run`: start the graph, approve
  over HTTP, then resume from a **real subprocess** — different interpreter, different
  memory space, no shared graph object, no shared connection. Anything done in-process
  would prove in-memory continuation, not durable checkpointing.

**Three findings, and the first two are the same mistake twice:**

1. **import-linter caught the layering break again, one layer deeper than week 6's.**
   `InvestigationRunner` was written in `application/`. It imports the compiled graph,
   the graph imports LangGraph, and so the application layer silently acquired both the
   framework and `infrastructure.logging`. ADR-006 is explicit — "the framework is a
   dependency in `agents/` only" — so the runner moved to `agents/`, and a new contract
   now enforces the sentence rather than trusting it. **Same class of error as week 6's
   `PlannerPort`, caught the same way**, which is the argument for having the contract
   at all: both violations were invisible in the import list of the file that caused
   them.

2. **An optional dependency that silently changed behaviour.** `PlanService` took
   `executions: ExecutionRepository | None = None` so it could be wired gradually — and
   the API forgot to pass it. Approvals therefore committed with **no execution to
   resume into**, and five graph tests failed a long way from the cause. Made required.
   The lesson is narrow and worth keeping: an optional constructor argument that turns
   off a business rule is worse than one nobody can forget.

3. **A module nothing imported had never been type-checked into existence.**
   `state.py` declared `errors: Annotated[list[NodeError], Field(default_factory=list)]
   = []` — both a default and a default_factory, which Pydantic rejects at class
   construction. Ruff and mypy both passed, because the error only fires when the module
   is *imported* and nothing imported it yet. The first test to touch it failed at
   collection. A reminder that "lint and types are green" says nothing about a module no
   code path has ever loaded.

**Verified end to end** against the running stack with the real 5,200-row churn dataset,
in genuinely separate processes:

```
process 1  run_investigation.py     → 6 checkpoints written, status AWAITING_APPROVAL,
                                       2 plans proposed, then the process exits
           (nothing is running)
HTTP       POST /plans/{id}/approve → APPROVED, execution row created
process 2  resume_investigation.py  → resumed_to: execute_plan, execution RUNNING
```

The planner, given the real leakage findings, chose `time_series_split` (the dataset has
a prediction cutoff) and used **none** of the leaking columns — `churn_status` and
`last_activity_date` were both excluded from every plan's `feature_columns`, which is
weeks 5 and 6 working together through the graph rather than in a test harness.

**Deliberately not built:** the `jobs` table and the queue (week 8), the real executor
behind `execute_plan` (week 9), and `revise_plan` (week 11 — it needs Skeptic findings
to revise against). `execute_plan` currently records that execution started, which is a
real state transition a test can assert; week 9 adds training beneath it without moving
the interrupt boundary.

**Week-7 close-out: the learning loop found a cross-project IDOR.**
`docs/learning/phase-07-graph-and-the-pause.md` records the five questions and their
grading — the strongest session so far, and it produced both a schema fix and a
correction to something this log asserted.

**The fix.** `executions.project_id` is a denormalised authz shortcut, and the table
shipped with two *independent* foreign keys — `investigation_id → investigations(id)`
and `project_id → projects(id)` — with **nothing tying them together**. One bad insert
pairing an investigation from project A with project B's id would make every
authorization query that trusts the shortcut hand project B's owner access to project
A's run. A cross-project IDOR created by the performance optimisation, in a product
whose whole value is trustworthiness.

Week 2 had already added `projects (id, owner_id)` for exactly this pattern; week 7
simply failed to use it. Fixed by adding a unique key on `investigations (id,
project_id)` and a composite foreign key from `executions` pointing at it, so a
mismatched pair is unrepresentable.
`test_an_execution_cannot_claim_a_project_its_investigation_does_not_belong_to` was
**verified to fail against the old schema** before the fix landed. Migration 0006 was
amended rather than superseded — it is unpushed and has run nowhere but a throwaway dev
database.

**The correction.** Both this log's migration and its docstring claimed the
`checkpoint_migrations` seed stops LangGraph "re-running its own steps" if `setup()` is
called. Measured this session, in both directions:

```
seed present  → setup() on an Alembic-built DB succeeded
seed deleted  → setup() succeeded anyway, and re-seeded the table
```

Every statement in `PostgresSaver.MIGRATIONS` is `IF NOT EXISTS`-guarded, so re-running
them is a harmless no-op. The seed avoids redundant DDL; it prevents no failure. **What
actually protects production is `run_setup=False`.** Both docstrings now say that, and
the claim is labelled as measured rather than assumed.

```
uv run pytest -q -m "not integration and not acceptance"   # 257 passed
uv run pytest -q -m integration                            # 94 passed
```

---

## Week 8 — the job queue — COMPLETE

ADR-004 chose a Postgres table over Celery on one argument, and building it made
that argument concrete rather than theoretical: **the outbox is the queue.** With an
external broker, "write the row, then publish the message" half-succeeds in both
directions — a dataset nothing will ever profile, or a job for a version that rolled
back. Because the queue is a table in the same database, `INSERT INTO jobs` is simply
the last statement of a transaction that was happening anyway, and there is no window
for it to fail in. `test_a_rolled_back_transaction_leaves_neither_the_row_nor_its_job`
is that sentence as an assertion.

**Four decisions taken (Sri, this session):**

1. **One job at a time per worker process; scale by process count.** The work is
   CPU-bound — pandas profiling now, sklearn training from week 9 — so threads buy no
   parallelism under the GIL while costing K leases to heartbeat, K jobs to drain on
   shutdown, and a blast radius of K jobs per crash. Stated cost: the process is idle
   during the I/O parts (S3, LLM), and N concurrent jobs need N processes, each
   holding its own connections against the cluster-wide `max_connections` ceiling.
2. **Cooperative cancellation now; a hard kill arrives with week 9's sandbox.** A
   cancel sets `CANCEL_REQUESTED`; the handler calls `ctx.check_cancelled()` at points
   where stopping is safe. Nothing is interrupted mid-write, so no half-written state
   is possible. Honest limitation: a job inside one long pandas call ignores the
   request until that call returns. Week 9 gets the hard path free, because the
   expensive work will be in a container the worker can kill from outside.
3. **The queue retries infrastructure failures only.** The planner already reprompts
   once internally (week 6), so a queue that retried everything would multiply the
   two: three attempts × two prompts is six LLM calls billed to reach a conclusion the
   first attempt already had. A handler that *recorded* a domain failure — planner
   produced nothing valid, investigation parked in `NEEDS_LLM` — returns normally and
   the job is COMPLETED. That is a result, not a queue failure.
4. **Tests drive handlers directly; a separate set uses real concurrency.** Most
   integration tests claim and run jobs inline, deterministically. The properties only
   threads can prove get their own tests — eight workers racing for five jobs, a
   stolen lease, a redelivery.

- [X] **`domain/jobs.py`** — the state machine and the policy, pure.

  `RetryPolicy` (exponential, full jitter, capped), `classify_failure`,
  `resolve_failure`, `LeaseState`, and one constructor per job type so the idempotency
  key is derived in exactly one place. The `rng` is injected, which is the only reason
  "with jitter off the sequence is exactly 1s, 2s, 4s" is assertable at all.

  **Why jitter is not optional:** an LLM provider going down fails every in-flight job
  at the same instant. Without jitter they all retry at the same instant too, and keep
  doing so in lockstep — a self-inflicted thundering herd that re-creates the spike on
  every round.

- [X] **Migration 0007 and the claim query.**

  Three indexes, all partial, each named for one query. `jobs_claim_idx` is
  proportional to the *backlog* rather than to the table: after a month of running
  this table is millions of COMPLETED rows and a handful of pending ones, and a full
  index would make every claim slower over time.
  `test_the_claim_query_uses_the_partial_index_rather_than_scanning_history` runs
  `EXPLAIN` and asserts the plan names the index — measured, not claimed (CLAUDE.md
  §4.5).

  Two deliberate departures from `data-model.md` §3.7, both now corrected in that
  document: cancellation statuses had to live on the **job** (a QUEUED job must be
  stoppable before it starts, and `profile_dataset` has no execution row to carry the
  state), and the idempotency index had to be **partial** ("one *outstanding* job per
  key", not "one ever" — otherwise re-profiling after a profiler upgrade is blocked
  forever by a COMPLETED row from last month).

- [X] **The lease, the heartbeat and the reaper.**

  A lease is a timestamp, not a held row lock, and the difference is the week's
  clearest idea: a lock dies with its connection and is invisible from outside, so
  nothing can tell a busy worker from a dead one. `lease_expires_at < now()` is a fact
  any process can read, which makes crash recovery a plain `UPDATE`.

  The heartbeat runs on **its own session, on its own connection** — not an
  optimisation. A `Session` is not thread-safe, and worse, the heartbeat must *commit*
  to make the extended lease visible; sharing the handler's connection would commit
  the handler's half-finished transaction along with it.

- [X] **Three handlers, two enqueue sites, and the 202s.**

  `profile_dataset`, `run_investigation`, `resume_investigation` behind a registry
  that resolves a type string through an **allow-list, never `importlib`** — `jobs.type`
  comes out of a database row, and a row is untrusted input. `POST /datasets` and
  `POST /plans/{id}/approve` both return **202** now, each naming the job it accepted,
  and `hld.md` §4.4's third write finally commits alongside the plan and the execution.

- [X] **The worker process** (`app/worker/`, `uv run python -m app.worker`) — ADR-001's
  second process, with SIGTERM/SIGINT meaning *finish the current job, then stop*.

- [X] **A seventh import-linter contract: nothing imports the worker.** Verified the
  way week 7 verified its own: planted `from app.worker.loop import Worker` in
  `application/jobs.py`, watched it break, removed it, confirmed green.

- [X] **Tests** — 34 unit, 34 integration.

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 291 passed
  uv run pytest -q -m integration                            # 128 passed
  uv run lint-imports                                        # 7 kept, 0 broken
  uv run mypy src/app                                        # 84 files, clean
  ```

  The one that decides the week is `test_concurrent_workers_never_claim_the_same_job`:
  eight threads on eight separate connections hit the claim query behind a barrier, so
  they contend in the same instant. Five jobs, five claims, five distinct workers.
  Without `SKIP LOCKED` they would serialise behind one row lock and the queue's
  concurrency would be one; with a naive `SELECT` then `UPDATE` two of them would claim
  the same job.

**Four findings:**

1. **A worker that lost its lease could still write a terminal status.** The first
   version of `complete()` and `fail()` matched on `id` alone. The sequence that breaks
   it: worker-1 claims, is paused past its lease, the reaper requeues, worker-2 claims
   and starts — and then worker-1 wakes up and writes COMPLETED over a job that is
   actively running. Fixed with `AND locked_by = :owner` on every terminal write, which
   also means the executor can *detect* it and report `LEASE_LOST` rather than
   reporting success for work another process owns. This is the subtlest bug in the
   week and it was not in the plan; `data-model.md` §3.7 now records it as the fifth
   thing to be able to explain about the claim query.

2. **Postgres would not infer the type of a bare parameter in `:owner IS NULL`.**
   `AmbiguousParameter: could not determine data type of parameter $5`. Fixed with
   `CAST(:owner AS TEXT)`, and the same for `CAST(:retry_at AS TIMESTAMPTZ)` inside a
   `CASE`. Small, but a good reminder that raw SQL gives up the type information the
   ORM was quietly supplying — the cost of the exception this module makes for the
   claim query.

3. **The reaper sets `run_after` to the time it ran, which broke a test that moved the
   clock for the reaper but not for the claim.** The test was wrong, not the code, but
   it is worth recording: the tests that reason about expiry inject `now` rather than
   sleeping, and every call in such a test has to share the same shifted clock or it is
   quietly asking a different question.

4. **The losing side of a split-brain race treated success as failure** — found while
   grading the week-8 learning loop, by tracing the scenario in question 1 through the
   code rather than through the design. `ProfilingService.profile_version` checks for an
   existing profile *before* the parse, so two workers overlapping on one job both pass
   that check and the second only discovers the first at its INSERT. The data was never
   at risk (`dataset_profiles` is UNIQUE per version, so exactly one profile exists
   either way), but the loser propagated the violation as a failure and burned a retry
   plus a full re-parse to reach a conclusion that was already true.

   Two things had to change. The conflict now surfaces as a typed `ConflictError` at
   the write that caused it — `add_profile` flushes explicitly, because otherwise the
   INSERT stayed pending until the *next* statement's autoflush raised a raw SQLAlchemy
   `IntegrityError` from a line that looked like an unrelated UPDATE, bypassing the
   `UnitOfWork` port's promise that conflicts arrive as `ConflictError`. And
   `profile_version` now catches it, re-reads, and returns the winner's profile with
   `was_cached=True`.

   This is the consumer half of ADR-004's "at-least-once delivery plus idempotent
   consumers", and `data-model.md` §3.7 had already specified it exactly: never
   check-then-insert, let the unique index be the arbiter, and **catch the violation**.
   We were doing the first two and not the third. **Losing a race to another worker is
   success, not failure** — the work the caller asked for is done.

**Verified in a real process**, not only in tests. A job enqueued by hand, then
`uv run python -m app.worker --once` against the running stack:

```
job.claimed   job_type=profile_dataset  attempt=1  correlation_id=<job id>
job.finished  outcome=DEAD  error="NotFoundError: dataset version not found"
```

DEAD on the first attempt rather than retried three times, which is the failure
policy behaving as designed: a dataset version that does not exist will not exist in
thirty seconds either. The job id is the correlation id on every line.

**Verified end to end** — `test_upload_investigate_approve_and_resume_are_all_driven_by_the_queue`:
four HTTP calls and a worker, no scripts, no in-process graph.

```
POST /datasets                  → 202 PROFILING, profile_dataset queued
worker.run_once()               → profile + findings written
POST /investigations            → 202, run_investigation queued
worker.run_once()               → graph runs to the interrupt, AWAITING_APPROVAL, 2 plans
POST /plans/{id}/approve        → 202, plan + execution + resume job in ONE transaction
worker.run_once()               → resumed from the checkpoint, execution RUNNING
```

The three scripts from weeks 4 and 7 are no longer how anything happens. Their bodies
were not touched: the queue changed *who* triggers the work, which is the clearest
evidence weeks 4 and 7 drew their boundaries in the right place.

**Deliberately not built:** a dead-letter *replay* endpoint (nothing consumes DEAD
jobs yet — `SELECT * FROM jobs WHERE status = 'DEAD'` is the interface for now), a
cancellation HTTP route (`request_cancellation` exists and is tested; no route needs
it until there is a UI in week 12), `LISTEN/NOTIFY` (ADR-004 accepts ~1s of polling
for jobs measured in minutes, and there is no measurement saying otherwise), and a
Dockerfile for the worker (compose still ships infra only; that arrives with the
sandbox in week 9).

---

## Week 9 — the sandbox and the experiment executor — COMPLETE

`execute_plan` had been recording that execution started and stopping there since
week 7. Week 9 put the real thing underneath it **without moving the interrupt
boundary**, which was the point of week 7 building the boundary first.

The framing that decided every design choice: **a sandbox is not a filter on inputs,
it is an assumption that the code inside it is already compromised.** The container
gets a CSV and a JSON document. It gets no database URL, no S3 key, no token, no route
to the internet. If it is entirely owned, the worst outcome is a wrong number in a
JSON file — and week 11's Skeptic exists to be suspicious of numbers.

**Four decisions taken (Sri, this session):**

1. **One container per experiment, folds inside.** Five folds of one plan are the same
   code on the same data; they are not adversarial to each other, so per-fold
   containers would buy separation between things that do not need separating at 5x
   the container starts and 5x the CSV parse. Measured: ~1.7s end to end for a 5-fold
   logistic regression, of which ~1.2s is container start.
2. **Our own runner module, shipped into the image.** `app/sandbox/runner.py` is real
   code in this repo, so the whole training path is importable and gets millisecond
   unit tests, while the isolation gets its own slow tests against real containers. It
   also reuses `PlanSpec` directly — the document the executor interprets is the exact
   model Pydantic validated, with no second parser to drift.
3. **Close `threat-model.md` §90.1 this week.** Week 4 accepted un-isolated CSV parsing
   as a residual risk with an explicit closing condition. It is closed, not re-dated.
4. **Metrics only; `artifact_uri` stays NULL.** Nothing in V1 reads a fitted model
   back, and a stored model is a pickle — the deserialisation vector ADR-005 names. The
   column stays, documented as unused, for when a download feature has a consumer.

- [X] **`ml/training.py`** — ADR-003's executor, pure.

  `PlanSpec` in, numbers out. No database, no object store, no Docker. A literal dict
  from allow-listed `model_key` to constructor, with no `importlib`, no `getattr`, no
  dotted-path parsing — `test_a_model_key_never_reaches_a_dynamic_import` asserts that
  against the **AST**, after the first version grepped the source and failed on its own
  docstrings saying importlib is never used.

  The test that matters most is
  `test_preprocessing_is_fitted_inside_the_fold_not_on_the_whole_dataset`. Fitting a
  scaler or imputer before splitting leaks the test fold's mean into training, the
  score comes out optimistic, every fold agrees, and nothing about the plan looks
  wrong. Committing that in our own executor would be the most embarrassing possible
  bug in this project.

- [X] **`domain/sandbox.py`, `sandbox/{runner,launcher,limits,inprocess}.py`**

  The contract is a **port in `domain/`**, not a module in `sandbox/`. It was written
  in `sandbox/protocol.py` first and that placement did not survive the layering:
  `application/execution.py` would have had to import the launcher, dragging
  `infrastructure.logging` and the Docker SDK into the application layer — exactly as
  week 7's runner dragged in LangGraph. Same correction, third time, caught by the
  same contract.

- [X] **`deploy/sandbox.Dockerfile`** — the image as a security control.

  Installs pandas, numpy, scikit-learn and pydantic; copies `domain/`, `ml/` and
  `sandbox/` only. No SQLAlchemy, no psycopg, no boto3, no Docker SDK — a compromised
  container has no driver to connect with and no client to exfiltrate through. Its
  final `RUN` imports the runner, so a forbidden import fails the **build**. The rule
  is physical, not advisory.

- [X] **Migration 0008** — `experiments`, `experiment_runs`, `metrics`.

  Per-fold rows rather than an averaged number, because week 11 judges an improvement
  against fold-to-fold variance and a mean computed at write time has already
  destroyed the evidence. `experiments (execution_id, plan_version_id)` is unique, and
  that constraint is what makes the whole execution path idempotent under ADR-004's
  at-least-once delivery.

- [X] **`application/execution.py`** — the use case, and one real judgement call.

  It runs **two** experiments from one approval. `hld.md` §4.3 says "baseline first,
  then candidates", but approval approves one *version*: a reviewer who picks the
  candidate has not separately clicked approve on the baseline beside it. Executing
  only what was clicked would produce a candidate's ROC AUC with nothing to compare it
  to — the exact "0.94 sounds good" failure this product exists to prevent. So
  approving a candidate is treated as approving its comparison floor, which is
  defensible because the behaviour is specified, a registry baseline is trivially safe
  by construction, and the baseline comes from the same proposed set the reviewer saw.
  A second *non-baseline* model is never run.

- [X] **§90.1 closed.** `ProfilingService` takes a `SandboxPort` as a **required**
  argument and parses inside the container. `profile_csv` is byte-for-byte week 4's
  function and the caps still run first; what changed is where.
  `test_a_normal_csv_profiles_identically_inside_and_outside_the_container` asserts
  moving it did not perturb the answer — a closing condition honoured by accidentally
  changing the output would not be honoured at all.

- [X] **§95 opened, honestly.** The worker holds the Docker socket, which is
  root-equivalent on the host. A sandbox whose control plane can start a privileged
  container has *moved* the trust boundary, not removed it. Recorded with what is
  mitigated (the socket is unreachable from anything sandboxed; the SDK is not even in
  the image), what is not (worker compromise is host compromise), and a closing
  condition (a socket proxy, which is week 12's deploy work).

- [X] **Two more import contracts, both verified against a planted violation.**
  scikit-learn may only be imported by `ml/` and `sandbox/` — a model fitted anywhere
  else is a model fitted with no memory limit and the worker's credentials. And
  `app.sandbox.runner` may reach nothing with credentials or a network.

- [X] **Tests** — 24 unit, 27 integration (13 execution + 14 isolation).

  ```
  uv run pytest -q -m "not integration and not acceptance"   # 315 passed
  uv run lint-imports                                        # 9 kept, 0 broken
  uv run mypy src/app                                        # 92 files, clean
  ```

  The isolation suite starts a real container per test, and there is no honest
  alternative: a mock would assert that we passed some keyword arguments, not that a
  process is confined. It checks no network, no DNS, read-only rootfs, `noexec`
  scratch, non-root uid, `CapEff` all zeros read from `/proc/self/status`, no
  credentials in the environment, and a binding pid limit — plus
  `test_the_launcher_passes_every_flag_these_probes_assert`, which exists because those
  probes reproduce the flags through the CLI and would otherwise keep passing if
  `launcher.py` silently dropped one.

**Five findings, and three of them were silently-useless controls:**

1. **`value = value` does not detect NaN in Postgres.** The classic IEEE 754 finiteness
   test relies on NaN being equal to nothing including itself. Postgres deliberately
   departs from the standard — NaN equals itself and sorts above everything, so float
   columns have a total order for B-tree indexes. Measured:

   ```
   SELECT 'NaN'::float8 = 'NaN'::float8;   -- t
   ```

   The constraint shipped accepting NaN and only the parametrised `[NaN]` case caught
   it. The worst class of constraint bug: one that looks like a control, passes review,
   and enforces nothing. Now `value <> 'NaN'::float8`.

2. **Timeout detection was broken on Windows and would have shipped.** `container.wait`
   surfaces a timeout as `requests.ReadTimeout` over a Unix socket but as a
   `ConnectionError` wrapping `urllib3`'s `ReadTimeoutError` over a named pipe — a type
   with no "Timeout" in its name. The first `_is_timeout` matched the outermost type
   only, so the exception escaped and the container was left running. It now walks
   `__cause__`/`__context__` and matches names *and* messages.

3. **A mislabelled error code would have sent somebody to debug the wrong system.**
   `execute_plan` mapped every `ServiceUnavailableError` to `sandbox_unavailable` — but
   `ObjectStore.download_to_file` raises the same type, so a wrong-bucket S3 failure
   was reported as a sandbox problem. Renamed `EXECUTION_DEPENDENCY_UNAVAILABLE`, which
   is what the node can actually know; the message, from the adapter that failed, says
   which.

4. **The service had a hidden precondition, and a week-7 constraint found it.**
   `ExecutionService.execute` relied on the graph node having called
   `mark_execution_running` first. `executions_timing_check` — "finished_at IS NULL OR
   started_at IS NOT NULL" — rejected the closing UPDATE the moment anything else
   called it. The constraint was right and the code was wrong; the service now owns its
   whole lifecycle.

5. **A leaked `Session` in a test helper hung the suite rather than failing it.** The
   first `_service` helper returned a service holding a session nobody closed, so each
   test left a connection idle in a transaction and `clean_tables`' `TRUNCATE` blocked
   forever. No assertion, no traceback, just a suite that never finished — the worst
   way for a test bug to present.

   A sixth, smaller: `docker/` as a directory name at the repo root shadowed the
   `docker` package for mypy under `namespace_packages`, which reported that the SDK
   "has no attribute from_env". Runtime was never affected, which is exactly what makes
   a type-checker-only collision worth an afternoon. Renamed to `deploy/`.

**Verified end to end**, with real containers, in genuinely separate processes:

```
POST /datasets           → 202, profile_dataset queued
worker                   → parsed INSIDE a container, profile + findings written
POST /investigations     → 202, run_investigation queued
worker                   → graph runs to the interrupt, 2 plans proposed
POST /plans/{id}/approve → 202 (the candidate), plan + execution + resume job, one txn
worker                   → BASELINE container, then CANDIDATE container
                           10 experiment_runs, 20 metrics, execution COMPLETED
```

and `test_a_separate_operating_system_process_can_resume_the_run` now drives the
**real Docker sandbox** from a subprocess that shares nothing with the test but the
database.

**Deliberately not built:** fitted-model artifacts (decision 4 above), a socket proxy
(§95's closing condition, week 12), per-node cancellation inside a super-step (week 11
adds the longer graphs that need it), and GPU or distributed training (out of V1).

---

## Week 10 — evidence, claims, and the claim graph — COMPLETE

Week 9 ended with rows in `metrics`: `pr_auc = 0.83` on fold 3 of experiment X.
**A number is not evidence.** Week 10 is the layer that turns a measurement into
something citable — a number plus its provenance plus the question it answers —
because week 11's Skeptic cannot reason over raw floats, and CONTEXT.md §16's
guardrail ("an LLM that cites evidence which does not exist fails the write")
needs citable rows to exist before it means anything.

The sentence that decided the week: **the claim is prose and the edge is
arithmetic.** The planner wrote "logistic regression should beat the
majority-class floor on pr_auc." Whether the row linking that sentence to the
measurement says `SUPPORTS` or `CONTRADICTS` is decided by the sign of a
subtraction and the metric registry's `greater_is_better`. A model that oversold
itself gets a `CONTRADICTS` edge against its own sentence, written by code it
cannot reach.

**Two decisions taken (Sri, this session):**

1. **Claims come from the planner, and the relation is computed.** The
   alternative — evidence only, claims deferred to week 11 — would have shipped
   `claim_evidence` untested against real data, and the untested table is the one
   that breaks next week. The alternative in the other direction — the evidence
   layer asserting its own claims — is why `claims.created_by` has no
   `evidence_agent` member: a component that both states a claim and supplies the
   evidence for it has marked its own homework.
2. **Four evidence kinds, including `DATASET_PROFILE`.** Week 11's "was this
   metric appropriate for a 3% positive class?" check has to cite an evidence id,
   and without the profile summary its most important finding would be the one
   with nothing behind it.

**Built:**

- `domain/evidence.py` — the derivation, pure and stdlib-only (`statistics`, no
  numpy, no scipy). `domain/` and not `ml/` because no ML library is involved and
  because week 11's verdict policy is domain policy that reads these types.
- Migration 0009 — `evidence`, `claims`, `claim_evidence`, with the composite FK
  to `investigations (id, project_id)` that week 7 established.
- `application/evidence.py` — the use case: reads experiments, runs and metrics,
  derives, and writes evidence + claims + edges in **one transaction**.
- `collect_evidence` — a sixth graph node, added as one node and one edge on the
  existing graph rather than as a second graph.
- `GET /investigations/{id}/evidence` and `/claims`, read-only, with
  `tests/security/test_evidence_access.py` holding the authorization to account.
- The planner now writes a per-plan `rationale` (see below).

**Four things worth being able to explain:**

1. **Idempotency is by derivation key, not by execution — and that was a bug
   before it was a design.** The first version asked "has this execution been
   collected?". It fails twice: an execution whose containers all died writes no
   execution-scoped evidence, so the check finds nothing and re-derives the
   dataset-level rows into a unique violation; and week 11's revise-and-rerun
   gives one investigation a second execution that re-derives the same
   `LEAKAGE_SIGNAL` keys. Keying on what each row is derived *from* handles both.
   Paired with `evidence_derivation_key_uq`, never the check alone — two
   concurrent deliveries can both pass a check before either commits.
2. **Folds are paired by index, never by position — and only when the split matches.** Both experiments ran the
   same folds of the same data with the same seed, so differencing fold *i*
   against fold *i* removes the difficulty both models faced and leaves the
   difference between the *models*. A positional `zip` would produce a number
   that looks exactly like a paired comparison while differencing fold 0 against
   fold 3 — it never raises, and it makes every comparison quietly meaningless.
   When the indexes do not line up, the payload says `paired: false` and reports
   a difference of means instead of inventing pairs.

   **Corrected during the learning loop:** index equality is not by itself evidence
   that two folds are the same rows. Fold 0 of a 3-way split and fold 0 of a 5-way
   split share an integer and nothing else, and the first version would happily
   difference them and stamp `paired: true` on the result — a claimed precision that
   does not exist, with nothing raising. `_same_split` now compares the two stored
   `validation_spec` documents (strategy, `n_splits`, shuffle, seed) before any pairing
   is attempted, failing closed on an unknown spec, and a `pairing` field records which
   of `by_fold_index` / `validation_differs` / `no_common_folds` happened. The subtler
   case is a differing *seed*: same strategy, same fold count, different rows, and
   nothing about the shapes looks wrong.
3. **`greater_is_better` comes from the registry.** On `rmse` the better number
   is the lower one. The raw delta is stored as measured and a *signed* delta —
   positive means better, whatever the metric — is what the relation reads.
   `test_lower_is_better_metrics_are_not_inverted` is the test that fails if
   anyone ever hard-codes "higher wins".
4. **Week 10 decides direction; week 11 decides strength.** A comparison says the
   candidate scored higher or it did not. It does not say the difference is
   meaningful — so `+0.0001` still `SUPPORTS`, and the payload carries
   `signed_delta_stdev` and the per-fold deltas so the Skeptic can disagree with
   the direction on the evidence. `claim.status` stays `PROPOSED`,
   `claim.confidence` and `claim_evidence.weight` stay NULL: those are the
   verdict policy's to write, and a number here would be one nobody computed.

**A week-6 gap this surfaced.** `PlannerOutcome.rationale` was a single
outcome-level string that the planner never actually set, so every
`plan_versions.rationale` was NULL — and the claim design depends on it. The fix
keeps prose **out of the execution contract**: the model is asked for a
`rationale` per plan, and `_split_rationale` pops it out of the document *before*
`PlanSpec.model_validate`, because `PlanSpec` is `extra="forbid"` and would
otherwise reject the whole plan for carrying a sentence. That is the right
failure to design around rather than relax — the spec is what reaches the
sandbox (ADR-003), and prose does not belong in it. Model output, so it is capped
at 2,000 characters where it enters the system.

**Two week-7 assertions were updated, not weakened.** `test_graph_flow` expected
a resume to end at `execute_plan`; the graph is longer now, so ending there would
mean it stopped early. They now assert `collect_evidence` **and**
`evidence_count > 0` — so the subprocess test proves a process sharing nothing
with the test but the database trains models *and* derives citable evidence from
them.

**Deliberately not built:** the Skeptic's verdict policy, `skeptic_reports`,
`decisions` and `cited_evidence` validation (all week 11), evidence for `info`
level findings (descriptive, not evidential — forty of them would bury the two a
reviewer must read), and a significance test (week 11's, computed from the fold
spread this week stores).

**Verified**: 266 unit tests, the full integration suite and 97 security tests
pass, `mypy --strict` clean on `domain/` and `application/`, and all nine
import-linter contracts kept.

---

## Week 11 — the Skeptic, the Decision engine, and the revision loop — COMPLETE

The week the plan names explicitly as the finish line: "Skeptic check registry +
verdict policy + Decision engine → golden-path test goes green." It does — the
week-0 acceptance test, red on purpose since week 0, now runs end to end against
real Postgres, MinIO and a sandboxed training run, and passes.

The sentence that decided the week, extending week 10's: **the claim is prose and
the edge is arithmetic; the finding is a fact and the verdict is a policy.** Eight
deterministic checks turn evidence into `SkepticFinding` objects; `decide_verdict`
is a pure function of those findings and nothing else — no evidence, no database,
no LLM — the same separation `ml/leakage.py`'s detector registry already proved
out for findings themselves.

**Three decisions taken (Sri, this session):**

1. **A hand-rolled exact paired t-test, not scipy, not a critical-value table.**
   `CONTEXT.md` §35's own worked example reports a p-value, which a table can never
   produce; `ml/association.py` had already set this project's precedent — hand-roll
   the ~50 lines of deterministic statistics rather than add a dependency for one
   function. `domain/significance.py` implements the regularized incomplete beta
   function via a continued fraction (Numerical Recipes §6.4) and is checked against
   five rows of a printed t-table (df 1, 2, 4, 9, 19 at α=0.05) before anything
   downstream trusts it.
2. **Claims come from the planner, checks come from a registry, and the two only
   ever meet inside `decide_verdict`.** No `evidence_agent`, no `skeptic_agent`
   writing its own evidence — a component that both asserts a claim and supplies
   the evidence for it has marked its own homework. Eight checks
   (`ComparisonCheck`, `StatisticalSignificanceCheck`, `VarianceCheck`,
   `LeakageResidualCheck`, `MetricAppropriatenessCheck`, `ValidationStrategyCheck`,
   `DegenerateScoreCheck`, `DatasetProblemsCheck`) map to CONTEXT.md §35's eight
   named categories, several deliberately defense-in-depth: `LeakageResidualCheck`'s
   critical branch and `ValidationStrategyCheck` should never fire, because
   `plan_validation.py` already gates both before execution — Open/Closed only means
   something if a check registry does not quietly assume an earlier gate is
   infallible.
3. **`recommendation` and `confidence` are computed, never asked of the model** —
   the same split `skeptic` uses, extended to `decide`. `domain/decision.py` maps
   verdict → recommendation/confidence with two pure functions; the LLM narrates
   `reasoning`/`tradeoffs`/`limitations`/`next_steps` and may cite evidence, and
   every citation is validated against the investigation's real evidence set before
   the narration is accepted — CONTEXT.md §16's guardrail, and
   `tests/agents/test_decision.py::test_a_hallucinated_evidence_id_is_rejected_not_filtered`
   is threat-model.md §166's `test_hallucinated_evidence_id_rejected` by name.

**Built:**

- `domain/significance.py` — the t-test, pure stdlib (`math`, `statistics`).
- `domain/skeptic.py` — `SkepticFinding`, `SkepticContext`, eight checks, `run_checks`,
  `decide_verdict` (`POLICY_VERSION`).
- `domain/decision.py` — `recommendation_for`, `confidence_for`,
  `DecisionNarratorPort`.
- `agents/decision.py` — the LLM-calling implementation: reprompt-once-then-fail,
  the same shape as `agents/planner.py`.
- `agents/planner.py` extended with `generate_revision` — one plan, addressing the
  Skeptic's findings, refusing a second baseline (the original stays valid and
  `ExecutionService._find_baseline` finds it on its own).
- Migration 0010 — `skeptic_reports` (`UNIQUE (execution_id)`, added beyond §3.6 for
  the same idempotency reason every prior week's extension exists) and `decisions`
  (`cited_evidence UUID[]`, the one place in this schema an array is correct rather
  than the mistake `claim_evidence` avoided — see the migration for why the two
  cases differ).
- `application/skeptic.py`, `application/decision.py` — the use cases; `evaluate`
  takes no `LLMPort` at all, so the verdict is provably a function of evidence.
- Three new graph nodes — `skeptic`, `revise_plan`, `decide` — and the graph's first
  **loop**: `_route_after_skeptic` (the only place `revisions < 2` is checked)
  sends an unsupported verdict to `revise_plan`, which always leads back to
  `await_approval`, so a revision gets the same human review a first proposal did.
- `GET /investigations/{id}/skeptic-reports` and `/decision`, read-only, with
  `tests/security/test_skeptic_access.py` holding the authorization to account.

**Corrected mid-build, twice, both caught by testing rather than assumed:**

1. **The pairing guard had a real gap, caught in the learning-loop quiz, not by
   me.** The first `_paired_deltas` keyed folds by `fold_index` alone. Fold 0 of a
   3-way split and fold 0 of a 5-way split share an integer and nothing else — no
   pairing relationship at all — and the function would difference them anyway,
   stamping `paired: true` on a number that claims a precision it does not have.
   `_same_split` now compares the stored `validation_spec` (strategy, `n_splits`,
   shuffle, seed) before any pairing is attempted, and the payload carries a
   `pairing` field (`by_fold_index` / `validation_differs` / `no_common_folds`)
   naming which happened and why.
2. **Two of this week's own integration tests assumed a happy path the data never
   promised.** The existing toy fixture CSV (`churn = i % 2`, independent of every
   feature by construction) produces a real, honest `UNSUPPORTED` verdict — p ≈
   0.50 on a 0.7-percentage-point edge, which is CONTEXT.md §35's own worked
   example playing out on real numbers nobody staged to match it. The tests that
   assumed `SUPPORTED` were wrong, not the system; fixed to assert the verdict the
   real numbers actually produce, which is a stronger test than the one it
   replaced. The golden-path acceptance test uses a **separately engineered**
   dataset for exactly this reason — 2,000 rows with genuine signal in `tenure`
   and `support_tickets`, so the happy path is deterministic rather than hoped for.

**A correction to the week-0 acceptance test's own assumption, made explicit rather
than worked around quietly.** Its draft expected "skeptic_reports findings
referencing the planted temporal leak." That cannot be literally true in a
correctly-behaving system: `plan_validation.py` hard-blocks a plan that uses a
critically-leaking column before it is ever approved, so the leak never reaches
`execute_plan`, `collect_evidence`, or the Skeptic — it is caught at the gate, not
narrated afterward. The rewritten test proves the leak at the layer that actually
catches it (`dataset_findings`) and proves the Skeptic against the clean plan a
reviewer actually approved.

**Deliberately not built:** automatic leakage detection triggered by the graph
(`LeakageService.detect` is still driven by a script and by tests, the same gap
`hld.md` §124 already named — closing it is not a week-11 concern), a real
train/test gap for `DegenerateScoreCheck` (week 9 persists only per-fold *test*
metrics, so "overfitting" is checked via a documented proxy — a suspiciously
perfect score — rather than a measurement that does not exist), and a UI for any
of this (week 12).

**Verified**: 611 tests pass — the full unit, agent, integration and security
suites plus the now-green acceptance test — `mypy --strict` clean on `domain/`
and `application/`, and all nine import-linter contracts kept.

---

## Week 12

**Complete, apart from the demo recording**, which needs a screen and is the
one item nobody but Sri can produce.

**Built:** Prometheus metrics on the API and worker with route-template
labels (raw paths would have exploded cardinality), a provisioned Grafana
dashboard, `deploy/app.Dockerfile`, `docker-compose.prod.yml` behind Caddy
with automatic TLS, the React frontend over the whole flow, `README.md`,
`LICENSE`, and the load-test matrix.

**Two real LLM adapters**, which was not in the week-12 plan and became the
week's most useful result. ADR-010 shipped a port and a stub only, deferring
adapters "until a provider can actually be verified". Week 12 verified two:
Ollama and any OpenAI-compatible provider. That exercised ADR-010's central
claim for the first time — swapping providers touched one adapter and zero
agents — and **falsified its premise**. The ADR predicted small local models
could not produce valid `PlanSpec` JSON. A 3B model failed twice, but on
*shape*, not capability: correct model keys and metrics in a flat object
where the schema nests them. The prompt described the rules in prose and
never showed the shape. `_example_plan_json` now dumps a real `PlanSpec` into
the prompt, and the same 3B model got it right first try. ADR-012 records the
amendment: **Ollama is the reference path, hosted is an accelerator, the
default stays `stub` and fails loud.**

**The load test found the ceiling, and it was not the one we predicted.** Up
to 100 users: p95 27 ms against a 200 ms target, zero failures, throughput
scaling linearly. At 250 it collapses — throughput *down* to 15.5 RPS, CPU
*down*, 43.9 % failures — with
`QueuePool limit of size 5 overflow 5 reached, connection timed out`. So the
binding constraint is the **10-connection database pool**, not the 40-thread
threadpool. ADR-011 had named both candidates, picked the threadpool, and
written "including if we turn out to be wrong." It was wrong, which is the
best thing a written-down prediction can do. Full numbers, both client- and
server-side, in `docs/deploy/load-test-results.md`.

Measuring both sides mattered independently: client p99 sat at ~2000 ms at
low concurrency while the server's own histogram said 37 ms. A client-only
test would have sent someone hunting a bug inside the API that was never
there.

**A defect the load test exposed, not yet fixed:** pool exhaustion surfaces
as `500 internal_error`. It is a capacity condition and should be a 503 with
`Retry-After`. Tracked in `01 roadmap.md`.

**Also corrected this week:** `DatasetVersionResponse` never returned the
version's own id, so no client could reach `POST /investigations` at all —
found while building the frontend against the real API. Added
`GET /datasets/{id}/versions` and `GET /projects/{id}/investigations`, both
of which the UI needed and neither of which existed. A Caddy `respond` for
`/metrics` was silently unreachable because Caddy orders directives by its
own precedence, not file order. `docker-compose.prod.yml` never created the
MinIO bucket, because `ensure_bucket()` is gated to `local` on the reasoning
that production has IaC — which is not true when the compose file *is* the
infrastructure. And the containerised worker could not launch sandboxes at
all: a bind-mount path computed inside the worker's own filesystem means
nothing to the host's Docker daemon (Docker-outside-of-Docker), plus the
sandbox's fixed non-root uid could not write to a default-mode output
directory.

---

## Week 12.5 — the leakage detectors were never wired up

Found while preparing the demo, by tracing what a real upload triggers
instead of trusting this file.

**`LeakageService.detect()` had no caller anywhere in `src/`.** It ran from
`test_leakage_flow.py` and `test_golden_path.py` — both of which call it *by
hand as setup*. There was no `detect_leakage` job, and
`agents/nodes.py::investigate_dataset` only ever *reads* findings, with a
docstring pointing at "profiling and leakage jobs". The profiling job
existed. The leakage one did not.

So `leakage_summary()` — which counts only codes starting with `LEAKAGE_` —
returned empty for every investigation ever created through the API, the
leakage gate in plan validation never fired once in production, and
`graph.investigate_dataset` logged `critical: 0` for every dataset including
one with planted leakage. The measured recall of 1.000 was real, and
entirely disconnected from the product.

The golden-path test is what hid it: it proves the detectors work *and*
proves the gate blocks a leaking plan, while never asking who calls the
detectors. Both halves true, the seam between them untested.

**Fixed (Option A of three, chosen deliberately):** a `detect_leakage` job,
enqueued by `create_investigation` in place of the graph job, which runs the
detectors and **chains the graph job in the same transaction**. Either both
land or neither does — findings with no graph job parks the investigation
forever, and a graph job with no findings approves a plan against a check
that never ran. Migration `f3b81d0c92a5` widens `jobs_type_check`; the
database constraint caught the missing type on the very first run, which is
exactly what §6's "make bad states unrepresentable" is for.

**And the parse moved into the sandbox.** `LeakageService._load()` called
`pd.read_csv` in the worker process. That was harmless only because the code
was dead — wiring it up as-is would have put untrusted CSV parsing back in
the worker and quietly falsified `threat-model.md` §90's claim that the parse
runs inside the sandbox, which week 9 earned. So the sandbox protocol gained
`LeakageRequest`/`LeakageOutcome` (`PROTOCOL_VERSION` → 1.1.0) and
`LeakageService` now takes a required `SandboxPort`, exactly as
`ProfilingService` does. The detectors were already in the image —
`sandbox.Dockerfile` copies `ml/` wholesale — so they had been sitting there
since week 9 with nothing calling them.

**Verified live, not only in tests:** a real upload through the real API and
a real container produced `LEAKAGE_TARGET_DUPLICATE` on `churn_status` and
`LEAKAGE_TEMPORAL` on `activity_date`, and `investigate_dataset` logged
`critical: 2` where it had logged `critical: 0` for its entire history.
`tests/integration/test_leakage_wiring.py` asserts the thing nothing
asserted before: that *creating an investigation causes the detectors to
run*. 659 tests pass.

---

## Week 13 — Engineer Override

`01 roadmap.md` §4: `CONTEXT.md` §5 and §38 promise a human can redirect a
plan before it runs — "use gradient boosting instead, our infrastructure
already runs it" — and get a revised plan back. Until this week the only
verbs on a `PROPOSED` plan were Approve and Reject; the revision machinery
(`plan_versions.status`, the `SUPERSEDED` transition,
`created_by IN ('planner_agent','user')`) already existed but was reachable
only when the Skeptic rejected an *approved, executed* plan automatically.

**Built:** `POST /api/v1/plans/{id}/revise` (`requested_change`, `reason`),
which — like every other expensive path in this codebase — enqueues a job
rather than calling the LLM inside the request. The new `revise_plan` job
type (migration `cc7bde459453`, widening `jobs_type_check` exactly as
`f3b81d0c92a5` did for `detect_leakage`) is handled outside the graph
entirely: `PlanService.apply_human_revision`, built via the same
`agents.composition.plan_service_factory` the graph's own planner uses, with
no checkpointer opened, because a human revision is not a step in the
graph's state machine.

**Candidates only, not the baseline** — the one design decision this week
that was genuinely open rather than forced by an existing pattern.
`ExecutionService._find_baseline` resolves an investigation's baseline by
scanning every non-`REJECTED` version of every plan, including a
`SUPERSEDED` one. Letting this endpoint revise a baseline into the
non-baseline replacement every other revision path in this codebase is
required to produce would make `_find_baseline` silently fall back to the
original, just-superseded baseline — reviving a plan the human explicitly
replaced. `request_revision` refuses a baseline target outright (422).

**D3's separate budget**, not a reuse of the Skeptic's `revision_count`:
`investigations.human_revision_count`, its own column, its own `CHECK (<= 2)`
(same migration), its own atomic increment. The Skeptic's loop and a human's
own judgement were never the same resource, and `MAX_REVISIONS = 2` in
`agents/nodes.py` was never supposed to ration both.

**The gate still wins.** A human-requested revision runs through
`generate_revision` → `validate_plan` exactly as the Skeptic's own revisions
do — same schema, same leakage check, same reprompt-once-then-fail — with
the human's `requested_change`/`reason` text folded into a synthetic finding
and sanitised through the identical `_sanitise` call dataset column names go
through. A user is not an authority any more than a CSV header is.

**A latent gap, found and closed in the same file this week touched anyway:**
neither `_system_prompt` nor `_revision_system_prompt` ever actually
instructed the model to emit a `rationale` field, despite this file's own
week-10 entry claiming "the planner now asks for one per plan." The worked
examples never showed one either. `PlannerOutcome.rationale` would have kept
coming back empty for exactly the reason it did before — nothing told the
model the key existed. Both prompts and their worked examples now include
it, and the revision prompt frames it as "what changed, why, and the
trade-off" when human-initiated, which is what `01 roadmap.md` §4's
"From/To/Why/Trade-off" requirement actually needs on the wire — one prose
field, not a new schema, because prose still has no business in the
declarative `PlanSpec` (ADR-003).

**Order matters, and is tested:** the revision is generated and validated
*before* anything is written. If `generate_revision` exhausts its retry
budget, nothing changes — v1 stays `PROPOSED`, still reviewable — rather than
superseding it first and discovering there is nothing valid to replace it
with.

**Frontend:** a "Request changes" form on each non-baseline `PROPOSED` plan,
and `PlanCard` now shows the version number and "Requested by you" for a
`created_by: 'user'` version, so a superseded v1 sitting next to its v2 in
the existing plan list reads as a lineage rather than two unrelated cards.

**Verified:** `tests/integration/test_human_revision.py` — the same two-level
split week 12.5's `test_leakage_wiring.py` established: one path through the
real API and the real job registry (a human's HTTP request produces a real
v2, written by a worker that received nothing but a job row, and a
redelivered job does not spend a second turn of the budget), the rest calling
`apply_human_revision` directly to exercise the baseline restriction, the
budget `CHECK`, the leakage gate, and the no-planner-configured refusal
without a container start.

**A race found by the end-of-session quiz, not by review, and fixed the same
day.** `apply_human_revision` checked `version.status == 'PROPOSED'` once, at
the top of the method, *before* calling `generate_revision` — the slow step,
an LLM round trip with up to one reprompt. A worker whose lease is reaped and
redelivered to a second worker mid-call would return from that call holding
a stale, unrechecked belief that the version was still `PROPOSED`, then write
anyway: `supersede_version` no-ops harmlessly against the already-superseded
row, but `next_version_number` recomputes fresh at write time and
`add_version` is an unguarded insert, so it would land a second, superfluous
`PROPOSED` version alongside the one the first worker had already written.
Neither `plan_versions_plan_version_uniq` nor
`investigations_human_revision_count_check` would have caught it — the
version numbers never collide, and a count of `2` from two genuine (if
redundant) revision attempts doesn't exceed the budget. Fixed with a second
status check immediately before the write, re-reading the row after
`generate_revision` returns rather than trusting the read from before it.
Regression test:
`test_a_worker_that_finishes_late_does_not_duplicate_a_completed_revision`,
using a fake planner that mutates the row mid-call to stand in for the
second worker's entire commit. Full trace: `docs/learning/phase-13-engineer-override.md`
§4.

**Final numbers:** 672 tests pass, `mypy --strict` clean on `domain/` and
`application/`, all nine import-linter contracts kept.

Remaining work and every still-open gap: `01 roadmap.md` (repo root).

## Week 14 — cost, usage, and a real audit trail

`01 roadmap.md` §5. Two of `CONTEXT.md` §51's core tables, neither of which
existed: `agent_runs` (ADR-010 had said since week 6 that usage was
"recorded per node in `agent_runs`") and `audit_logs` (`threat-model.md` B2's
Repudiation row). Migration `d7a2e5f1c083`.

**The roadmap's premise was wrong, and that decided the design.** 14.1 said
`LLMUsage` "already flows through every call; it only needs persisting." It
reached the database on exactly one path — a planner that *succeeded*. A
planner rejected twice raised `PlannerRejectedError`, which carries no
usage; the Skeptic's and the Decision's narration never read
`response.usage` at all. Persisting what flowed would have costed the cheap
runs and lost the expensive failures. Decided with Sri: meter at the port.
`agents/metering.py::MeteredLLM` wraps `LLMPort` once per path
(`investigation_runner`, and the human-revision `Planner` in
`build_registry`); `metered()` is idempotent because a double wrap would
double-count. Each graph node runs inside `agent_run_scope`, a contextvar
the port adds usage to, and writes **one row per node execution** —
deterministic nodes included, so `execute_plan`'s sandbox time is visible —
in **its own transaction**, so a node that rolled back still records what it
spent. The human-revision job is metered as its own step, `human_revision`.

**Not idempotent, on purpose.** Every other table here survives
at-least-once delivery by changing nothing on a redelivery. A ledger must do
the opposite: a node redelivered after a lease reap ran twice and paid twice.

**`NODE_KINDS` in `graph.py`** makes `hld.md`'s LLM/DETERMINISTIC column
data, and `agent_runs_deterministic_has_no_tokens` makes the database refuse
a DETERMINISTIC row with tokens. `skeptic` and `decide` are LLM: their
narration spends tokens.

**Store tokens, not money.** `domain/usage.py` prices at read time from
`LLM_PRICES`. A step with zero tokens costs exactly `0.000000`; a step with
tokens on an unpriced model costs `null` — never zero, which would claim a
hosted call was free — and one unpriced step makes the total `null` with the
model named. `GET /api/v1/investigations/{id}/runs` serves it; the
investigation page has a "Cost & timing" panel.

**Audit, decided with Sri.** SUCCESS rows staged in the same transaction as
the change (register, login, upload, new version, investigation create,
approve/reject/revise); DENIED rows via `AuditTrail.deny` — rollback, stage,
commit, then raise — from the ownership helpers, for mutating callers only,
with `reason: foreign | not_found` visible to a reviewer and never to the
client. Append-only by trigger, including TRUNCATE. Residual risk: the table
owner can disable the trigger (`threat-model.md` §96).

**Three bugs found while building it:**
1. *A timing oracle I introduced.* The first version audited a wrong password
   but not an unknown email — so one path paid for a commit and the other did
   not, a systematic difference `verify_dummy_password` exists to remove. Both
   paths now write a row; the unknown-email row stores no email.
2. *SQLAlchemy flush order.* Without a `relationship()`, the unit of work does
   not order INSERTs by FK; `audit_logs` flushed before `users` and `register`
   failed its own FK. `AuditLogRow.actor` exists for that side effect.
   (`datasets` → `dataset_versions` has only ever worked by the same accident
   of mapper ordering.) Flushing in `add()` was rejected: it would raise a
   duplicate email as a raw `IntegrityError`, outside `UnitOfWork.commit`'s
   409 translation.
3. *Format drift:* zero cost serialised as `"0"` beside `"0.000256"`.

**Also:** five tests that hand-built `PlanService` now use
`plan_service_factory`, since `audit` is a required argument — required
because `PlanService`'s own constructor comment records what happened the
last time a collaborator was optional. LLM Prometheus metrics
(`llm_requests_total`, `llm_request_duration_seconds`, `llm_tokens_total`),
labelled by tier/outcome/model only — never an investigation id.

**Not built:** the per-investigation LLM *budget*. `agent_runs` is what it
would read.

**Final numbers:** 729 tests pass (golden path included), `mypy` clean on
`src/app`, nine import-linter contracts kept, frontend `tsc -b && vite build`
clean. The panel was type-checked and built, **not viewed in a browser**.

## Week 15 (part 1) — the missing API surface

`01 roadmap.md` §6, deliverables 15.4–15.7. Tracing (15.1–15.3) is deliberately
not part of this entry — split out because it is a new external service and a
cross-cutting instrumentation decision, not an extension of a pattern already
in the codebase. Four gaps closed, one of which needed its own decision.

**15.4 — `GET /api/v1/jobs/{job_id}`.** A `jobs` row has no owner column at
all: `payload` is ids only, and which id it holds depends on `type`
(`domain/jobs.py`). `JobReadService` (`application/jobs.py`) resolves
ownership by dispatching per type to the right chain — dataset→project for
`profile_dataset`, investigation→project for `detect_leakage` /
`run_investigation` / `resume_investigation`, plan→investigation→project for
`revise_plan` — and `test_every_job_type_resolves_an_owner` fails if a future
job type is added to `JOB_TYPES` without a matching branch, turning a silent
IDOR into a red test. Verified live: one real job of every type, produced by
the real API and the real worker registry, not seeded by hand
(`tests/integration/test_jobs_route.py`).

**15.5 — `GET`/`POST .../cancel` on executions.** A new `ExecutionReadService`,
deliberately not `ExecutionService` — that class owns `.execute()`, real
sandbox work CLAUDE.md §6 forbids inside a request, and the split is the same
structural trick `get_plan_service` uses to keep the planner unreachable from
HTTP. Cancel resolves the backing job by `resume:{plan_version_id}`, matching
`resume_investigation_job`'s own idempotency key, and calls the same
`request_cancellation` week 8 built with no caller. **Stated honestly, not
oversold:** cooperative cancellation is checked once, at the top of a handler
attempt — there is no per-node or mid-sandbox check, so a container already
training runs to completion or its own timeout. The endpoint's docstring and
`threat-model.md` §6 both say so; this did not change what week 8 already
decided, only who can reach it.

**A real bug, found by the tests this deliverable required.** The first
version of `request_cancellation` returned `202` and the job's status never
changed — `ExecutionReadService` had no `UnitOfWork` at all, so nothing ever
committed and `get_session`'s default rollback silently discarded the write.
Fixed by giving the service its own `uow` and committing explicitly, the same
shape every other write in this codebase follows. Caught by
`test_cancelling_marks_the_execution_and_requests_the_job_stop` reading the
job's row back from a second connection, not by trusting the response body.

**15.6 — `PATCH`/`DELETE /projects/{id}`, `GET /datasets/{id}`.** The dataset
GET reuses `DatasetService.get_owned_dataset`, built in week 14 with no route
until now. `DELETE` is the interesting one, and the decision changed mid-design.

The first plan, agreed with Sri, was a hard delete relying on the `ON DELETE
CASCADE` already on every FK from `datasets`, `investigations`, `plans`,
`executions`, `evidence`, `claims`, `skeptic_reports`, `decisions` and
`agent_runs` back to `projects` — refused unless the project was empty, S3-bucket
style. **Building the endpoint surfaced that `projects.deleted_at` and
`datasets.deleted_at` already existed** — columns and partial indexes
(`projects_owner_idx`, `datasets_project_idx`, both `WHERE deleted_at IS
NULL`) built in week 2/3, filtered by every read since, with no writer for
twelve weeks. That fact changes the correct answer: soft delete needs no
"refuse if non-empty" guard at all, because nothing cascades — a project with
a full evidence history deletes exactly as cleanly as an empty one. Went back
to Sri with the corrected framing before writing the DELETE handler; soft
delete is what shipped. `ProjectRepository.delete` sets `deleted_at`; nothing
under the project is touched, and `datasets.deleted_at` remains exactly as
unwritten as `projects.deleted_at` was — recorded in `data-model.md` §3.2
rather than left for the next person to rediscover.

Known and stated, not silently assumed: deleting a project does not stop an
investigation already running behind it. No worker checks `projects.deleted_at`
mid-job, the same way none checks `users.is_active` mid-job — both take effect
on the next thing a user does, not on work already in flight
(`threat-model.md` §6).

**A second real bug, found writing 15.6's own tests.** `UpdateProjectRequest`
added this codebase's first Pydantic `@model_validator` that raises a plain
`ValueError` ("at least one of name or description must be provided"). Every
call to it returned a `500`, not a `422`: FastAPI's `RequestValidationError.errors()`
puts the raw exception object in `errors()[i]["ctx"]["error"]`, and
`api/errors.py`'s handler shelled straight out to `json.dumps`, which cannot
serialize an exception. Fixed once, at the one place every route shares, with
`pydantic_core.to_jsonable_python(..., serialize_unknown=True)` — pydantic-core's
own answer to exactly this — and a standalone regression test
(`tests/unit/test_error_mapping.py`) so the next custom validator anywhere in
the codebase does not rediscover it as a customer-facing 500.

**Also corrected while auditing `01 roadmap.md` §1 for this week's closures:**
"User-initiated plan revision" was still listed as an open gap, though week 13
closed it — the strikethrough was never applied. Fixed in the same pass as
this week's four real closures.

**Final numbers:** 764 tests pass, `mypy` clean on `src/app`
(119 source files), nine import-linter contracts kept.

Tracing (15.1–15.3) is next: OpenTelemetry instrumentation, Jaeger in both
compose files, and a trace id joined to the structured logs that already
carry a correlation id.

---

## Pivot — Week 0 (2026-11-23): housekeeping and decisions

Branch `pivot/audit-mvp`, governed by `02 transition MVP plan.md`.

**Clean start.** Docker Desktop was not running, so the first test pass skipped
every integration test; started it and ran the full suite: **764 passed** (9m40s),
ruff and the nine import-linter contracts clean. Two files needed `ruff format`.
The ~138 uncommitted files went in as three commits on `main` before branching.
A first attempt to split the code commit by directory failed the `mypy` pre-commit
hook, because the hook checks only staged files and each half imports the other —
so the code went in as one commit rather than skipping the hook.

**Pool exhaustion fixed.** `QueuePool limit ... reached` surfaces as
`sqlalchemy.exc.TimeoutError`, which fell through to the generic handler as a
500 `internal_error`. Now a 503 `service_unavailable` with `Retry-After: 5`, via
the existing envelope. The test makes a *real* exhaustion (a one-connection
`QueuePool`, already checked out) rather than raising a hand-built exception,
and was confirmed to fail with `500 == 503` on the old code.

**Decisions recorded (docs only, no `src/` change yet).** ADR-013 (the pivot),
ADR-014 (capture and reconstruct), ADR-015 (trust model per mode, unpickle only
in a sandbox, Windows tracing mechanics), ADR-016 (supersedes *part* of ADR-003:
user code may run, only in the trace run; LLM-written code still never runs).
ADR-003's text is untouched; only its status line points to 016. `01 roadmap.md`
now opens with a "superseded until the gate" note and a Deferred list; its
share-token ADR reference was renumbered (013 is now the pivot). `CLAUDE.md` §5,
§10, §12 and §13 were updated so a later session does not read the old
priorities as current.

## Pivot — Week 0, part 2 (2026-12-04): fixtures, the audit package, the red test

**Six golden fixtures** (`tests/audit_fixtures/`): clean, `fit_before_split`,
`smote_before_split`, `entity_overlap`, `time_leak`, `post_outcome_column`. Each
generates its own seeded data (no downloads) and prints one `ROC AUC:` line.
Ground truth is **computed, never typed**: `build_audit_fixtures.py` runs each
notebook for the claimed score and its bug-free twin for the true score, and
writes `truth.json`. Measured:

| fixture | claimed | true | inflation |
|---|---|---|---|
| clean | 0.9087 | 0.9100 | -0.0013 |
| fit_before_split | 0.7985 | 0.5871 | +0.2114 |
| smote_before_split | 0.9824 | 0.7458 | +0.2366 |
| entity_overlap | 0.8846 | 0.5624 | +0.3222 |
| time_leak | 0.8195 | 0.5275 | +0.2920 |
| post_outcome_column | 0.9778 | 0.8105 | +0.1673 |

**A deliberate departure from the plan.** The plan's fixture 2 is "scaler before
split". A scaler fitted on all rows leaks almost nothing, so that fixture would
measure a drop near 0.00, be correctly CLEARED, and make the week-3 gate
("every planted bug CONFIRMED") unpassable by construction. `fit_before_split`
fits the scaler *and* `SelectKBest` on all rows of a 300x300 dataset, where
leakage is large. `test_audit_fixtures.py` pins this: every buggy fixture must
inflate by at least its `min_inflation`, and it also fails if a notebook on
disk drifts from its definition.

**`src/app/audit/`** exists, with an import-linter contract (10th) forbidding
`infrastructure`, `api`, `application`, `agents`, `worker`, `security`,
SQLAlchemy, psycopg, redis, boto3, fastapi and LangGraph. The contract was
proven to bite by planting a forbidden import and watching it break, then
removing it; a contract on a still-empty package would otherwise be vacuous.

**`tests/acceptance/test_audit_golden.py`** is red on purpose (17 tests, each
failing with `No module named 'app.audit.api'`), under its own marker
`audit_acceptance` and its own non-blocking CI job, `audit-golden`. It could not
share the `acceptance` marker: that job has been a hard gate since week 11, and
a known-red test there would mask a real regression. Its `run_audit` /
`AuditResult` interface is **provisional**; what is fixed is what it asserts.

**Found along the way:** `ruff` lints `.ipynb` files and its formatter rewrote
the generated notebooks, which would have failed the drift test; the generated
directory is now in `extend-exclude`. `imbalanced-learn` was added as a dev
dependency (the SMOTE fixture needs it); `nbclient`/`ipykernel` are not needed
until week 1.

**Week 0 is done by its exit criteria,** except one item: "fixtures run by hand"
is covered by the self-check test, not by a human.

**Next: Week 1**, starting with the Windows tracing spike (days 1-2): the hidden
setup cell through nbclient, `trace_runner` for scripts, and a `psutil`
process-tree kill. Fallback per ADR-015: Linux-first under WSL2.

---

## Pivot — Week 1, days 1-2 (2026-12-04): the Windows tracing spike

**Result: it works natively on Windows. The WSL2 fallback in ADR-015 is not
needed.** Hook injection, partial traces on failure, and the process-tree kill
all pass on Windows 11 with the repo's own interpreter.

**Built (`src/app/audit/trace/`).** `hooks.py` patches scikit-learn, and
xgboost/lightgbm/imbalanced-learn when present, in place: splitters,
`train_test_split`, the CV helpers, every estimator's `fit`/`transform`/
`predict`/`fit_resample`, and the metric functions. Events are JSON lines
flushed per event, so a killed run keeps its trace. `script_runner.py` runs a
script under the hooks with `runpy`. `notebook_runner.py` injects a hidden first
cell through nbclient into an in-memory copy (the user's file is never
touched), enforces a per-cell and a total budget, and kills the kernel's whole
process tree with `psutil` on every exit path.

**Tests (22 new, all passing).** Hooks are tested in subprocesses so the
monkeypatching never leaks into the pytest process. All six fixtures trace in
both script and notebook mode and print the score `truth.json` recorded.
A notebook that spawns a grandchild process and sleeps is killed at its budget,
and the grandchild is dead afterwards.

**Bugs found by the tests, not by review.**
1. Hooks patched only a class's own `__dict__`, so inherited methods
   (`TransformerMixin.fit_transform`, imblearn's `BaseSampler.fit_resample`)
   were never traced, which would have blinded the week-2 "fit before split"
   check. Now patched on the defining class, found through the MRO, restricted
   to sklearn/xgboost/lightgbm/imblearn modules.
2. sklearn's `available_if` guards are descriptors, not functions; replacing one
   makes `hasattr(pipe, "predict_proba")` lie. They are skipped, and a test
   pins it.
3. `time.monotonic` is ~15 ms-granular on Windows, so every event had `ms: 0`.
   Now `perf_counter`.
4. The final cleanup kill ran after the kernel had exited, when its pid could
   already belong to another process. The runner now holds a `psutil.Process`
   and checks `is_running()`, which compares creation time as well as the pid.

**Deliberate choices.** `nbclient`, `nbformat`, `ipykernel` and `psutil` became
main dependencies (they are what `pip install edml` needs); the server image
does not use them. On Windows the parent sets the selector event loop policy,
because zmq otherwise warns on every run. The parent process never executes
user code; the kernel does.

**Not yet done in week 1:** the `TraceRequest` sandbox type and the
`TraceRunner` port with the Docker runner; automatic claimed-score
identification from the trace; the 3-seed stability rerun; the capture artifact
(pickled clones and the raw frame), which week 2's reconstruction needs.

### Week 1, later the same day: the local half is complete

`PipelineTrace` and `identify_claimed_score` (`trace/model.py`), the
`TraceRunner` port and `LocalTraceRunner` (`trace/runner.py`) dispatching on
`.ipynb` / `.py`. **Week 1's local exit criterion is met and exceeded: all six
fixtures produce a trace in both modes, and the claimed score is identified
automatically in 6 of 6** (the plan asked for 5 of 6). The score rule prefers a
value that matches a number the notebook *printed*, and marks a
nothing-printed fallback `traced` (weak); with no scored call at all it returns
`None` and the CLI will ask rather than guess. Added `types-psutil` rather than
an `ignore_missing_imports`, per the repo's stubs-over-ignores rule.

**Still open in week 1:** the Docker runner (`TraceRequest` in the sandbox
protocol), the 3-seed stability rerun, and the capture artifact. The Docker
runner changes what the sandbox image contains and how it is mounted, so it
waits on a design decision recorded in the session summary.

### Week 1: the Docker runner (ADR-017, option A)

`DockerTraceRunner` and `deploy/trace.Dockerfile` (sandbox contents plus
nbclient/ipykernel/imbalanced-learn, versions pinned to what the local runner is
tested against; only `app/audit/trace` is copied in). It shells out to the
`docker` CLI, so no SDK dependency and no `app.infrastructure` import. Same
posture as ADR-005: no network, read-only rootfs, uid 65534, all capabilities
dropped, memory/cpu/pids limits, tmpfs `/tmp`. The notebook's directory is
mounted read-only at `/input`; `/output` is the only writable mount.

**Tests (10 integration + 5 unit, all passing).** All six fixtures trace in the
container with the same claimed scores as local. A hostile notebook's network
connect, DNS lookup, and writes to `/input`, `/` and `/etc` are all blocked. A
timeout leaves no container behind; a 4 GB allocation under a 256 MB limit is
reported as a failed run, not a hang. The parent treats `result.json` as hostile:
size cap, strict schema (`extra="forbid"`, no coercion), never unpickled.

**Week 1 status:** both runners done; claimed score 6/6. Still open: the 3-seed
stability rerun and the capture artifact (pickled clones plus the raw frame),
which week 2's reconstruction depends on.

### Week 1: seed-stability rerun, and week 1 is done

`hooks.install(seed_offset=N)` and `trace/stability.py`. **The one place hooks
stop being observe-only, and only when the offset is non-zero:** integer
`random_state`s on estimators, splitters and `train_test_split` are shifted for
the duration of the call and restored after it. Offset 0 is pinned byte-identical
to a plain `python script.py`. Alternatives rejected: replacing
`np.random.RandomState` globally (sklearn's own `isinstance` checks would break
on objects built before the patch) and rewriting user code (ADR-014). Not
re-seeded: user-written data generation, deliberately, since a real notebook's
data comes from a file.

Found writing it: `KFold.split` is a generator, so its body runs *after* the
wrapper returns; a shift around the call alone silently does nothing. The shift
now wraps each `next()`. Test pins it, and pins that `cv.random_state` is restored.

Measured on the fixtures (3 runs each): the single 90-row holdout in
`fit_before_split` moves visibly with the seed; `clean`'s 5-fold mean over
1000 rows stays within 0.02.

**Week 1 exit, all of it:** both runners trace all six fixtures; the claimed
score is identified 6/6; `--docker` is isolated (no network, read-only, killed on
timeout); stability rerun works through all three runners. **80 trace-related
tests pass** (unit, Docker integration, fixtures).

**Carried into week 2:** the capture artifact (pickled clones plus the raw frame
at the first fit). It is deliberately not started: its shape is dictated by what
reconstruction needs, so it is the first task of week 2, not the last of week 1.

---

## Pivot — Week 2, step 1 (2026-12-04): the capture artifact

`trace/capture.py`, written next to the hooks inside the user's process. Keeps
**unfitted `sklearn.clone`s** of every top-level estimator call, the CV
helpers' estimator and splitter, the split arguments, and the data they used
(deduplicated by content fingerprint). Written at exit (`atexit`, plus an
explicit call in the script runner), as `capture.pkl` (a dict of
*separately pickled items*, so one lambda inside a `FunctionTransformer` costs
that item, not the capture) and `capture_index.json`. **The parent reads only
the JSON index**, validated against an allow-list of kinds and a 1 MB cap.
Frames over 250k rows are subsampled with a fixed seed and flagged; a total
cell cap and a dataset-count cap stop a notebook turning the capture into a
copy of its heap.

**ADR-015 Rule 1 is now tested, not just stated:**
`tests/security/test_audit_no_parent_unpickle.py` replaces `pickle.load`,
`loads` and `Unpickler` with tripwires, runs a real script and a real notebook
through the parent, and asserts the artifact exists *and* was never opened. The
tripwire's own test proves it can fire. Contents are inspected by a child
process in tests, never the pytest process.

**A structural bug caught while wiring it:** both runners held their output in a
`TemporaryDirectory`, deleting the artifact the moment `run()` returned, before
any later stage could use it. They now keep the directory
(`PipelineTrace.artifact_dir`) and the caller owns cleanup
(`discard_artifacts()`); stability reruns discard theirs, since only the
baseline's capture is ever used.

94 trace tests pass (unit, security, Docker integration, fixtures).

### Week 2, step 2: structural checks (`audit/inspect/`)

`Hypothesis` (with `InterventionKind`, the allow-list week 3's `InterventionSpec`
will accept: a check cannot suggest anything outside it) and
`structural_hypotheses(trace)`: pure functions over trace events, so they run in
the parent with no pickle. Four kinds: `FIT_BEFORE_SPLIT`,
`SELECTION_BEFORE_SPLIT`, `RESAMPLE_BEFORE_SPLIT`, `SEARCH_SCORED_ON_TEST`.

**The technique: lineage by content fingerprint.** From the data a split
consumed, walk `x_out -> x` edges backwards to find every step that produced it.
A scaler fitted on all rows only raises a hypothesis if its output fed the
split. When fingerprints cannot be linked (`.values`, `.copy()`) the hypothesis
is still reported but marked `lineage="row-count"`, i.e. weak, rather than
silently dropped or silently trusted.

**Results on the fixtures:** `fit_before_split` yields `FIT_BEFORE_SPLIT`
(StandardScaler, SelectKBest, 300 rows, supervised) and `SELECTION_BEFORE_SPLIT`;
`smote_before_split` yields `RESAMPLE_BEFORE_SPLIT` (2000 -> more rows); **the
clean fixture and the three data-level fixtures yield none**, asserted
explicitly. Synthetic scripts cover: a scaler on unrelated data (weak lineage),
a scaler correctly fitted on train only (nothing), a search fitted on the test
partition, a reported `best_score_`, and a properly nested search (nothing).

`best_score_` is now a claimed-score candidate: a user who prints
`grid.best_score_` is claiming exactly that number.

**Still open in week 2:** the sandboxed analysis worker; canonical pipeline
reconstruction and the 0.005 fidelity replay; data checks on the captured
frame (the four existing detectors plus entity overlap, cross-split duplicates,
time ordering); metadata inference with a confirmation prompt.

## Audit MVP — Week 2, step 3: reconstruction and fidelity replay

- `reconstruct/plan.py` (pure, parent-side): turns a trace and its claimed score into a `ReconstructionPlan`
  (holdout | cv | unverifiable, with reasons). No claim, a search's `best_score_`, no split, or a cv call
  whose mean is not the claim → unverifiable with a stated reason, never a guess.
- `reconstruct/replay.py` + `analysis/worker.py` (unpickle; sandbox only): replays the user's own cloned
  estimators on the user's own captured arrays with the user's own split parameters. Result is strict JSON.
- `analysis/runner.py`: `LocalAnalysisRunner` (subprocess, timeout, tree kill) and `DockerAnalysisRunner`
  (same isolation flags as the trace container, capture mounted read-only). Worker output is parsed as hostile
  (size cap, strict schema); every failure becomes `unverifiable` with a reason.
- New import-linter contract: parent-side audit modules never import pickle (shown to fire by injecting one).
- `trace.Dockerfile` now also copies `analysis`, `reconstruct`, `inspect`; its build-time import check caught
  the missing `inspect` copy.
- Result: **all six fixtures reproduce their claimed score within 0.005**, locally and (two of them) in Docker.
- Not yet: data checks on the captured frame (entity overlap, cross-split duplicates, time order, the four
  detectors) and metadata inference with a CLI confirm.

## Audit MVP — Week 2, step 4: data checks (Week 2 exit met)

- `analysis/data_checks.py` runs in the worker on the captured frame and the user's own recomputed folds.
  It proposes candidates only; Week 3 interventions decide. Four checks: TARGET_PROXY_COLUMN → DROP_COLUMN,
  ENTITY_OVERLAP → GROUP_SPLIT, TIME_ORDER_IGNORED → TIME_SPLIT, CROSS_SPLIT_DUPLICATES → DEDUPLICATE_THEN_SPLIT.
- Honest limit: the capture holds only what the estimator and splitter saw, so a dropped ID or date column is
  invisible. Entity structure is inferred from float columns that repeat exactly; a user-confirmed column is
  accepted as a hint (`entity_columns`). The CLI prompt that supplies it lands with the CLI in Week 4.
- Calibration finding: at a first-guess threshold of 0.10 the proxy check flagged an ordinary strongest
  feature in 3 of 6 fixtures (clean f1 0.41, smote f0 0.25, fit_before_split 0.13); even the advisory
  0.30 floor would still flag clean. (An earlier version of this note wrongly said the run used 0.30.)
  Raised to 0.50, the strongest legitimate feature
  `ml/leakage.py` measured in its own suite. Precision on real notebooks is unmeasured until the Week-5 benchmark.
- Result: each planted data bug yields exactly its finding; clean and the two structural fixtures yield none.
- Reused only `ml/association.py` (pure) rather than the full detectors: those need a profile and `ProblemSpec`,
  which would pull `domain/` and `ml/profiling` into the trace image for advisory-grade signals.

## Audit MVP — Week 3: intervention engine and verdict (golden test green)

- **`analysis/interventions.py`** (worker-side): re-runs the user's protocol and a fixed protocol at paired
  repeats and returns raw per-repeat scores. Allow-listed `InterventionSpec` (`extra="forbid"`, bounded):
  MOVE_TRANSFORMERS / MOVE_RESAMPLING_INTO_FOLDS, DROP_COLUMN, GROUP_SPLIT, TIME_SPLIT, DEDUPLICATE_THEN_SPLIT.
- **`judge/verdict.py`** (parent, pure): CONFIRMED / SUSPECTED / CLEARED / UNVERIFIABLE from the per-repeat
  scores only. `domain/significance.py` gained `t_critical` (bisection on the same incomplete beta; checked
  against five printed t-table rows) and `paired_interval`. ADR-018.
- **`api.run_audit`**: trace → plan → replay (+ data checks) → hypotheses → interventions → judge. Corrected
  score measured with all confirmed fixes applied together.
- **Results (all six fixtures):** clean TRUSTWORTHY (corrected 0.9087 vs true 0.91); the five planted bugs
  INFLATED and CONFIRMED with CIs well above zero; corrected-score error 0.0004–0.0142 against a 0.02
  tolerance. `fit_before_split` (0.0142) is the thin one: 10 repeats of a single holdout.
- Fixes found on the way: the plan dropped sampler steps from the pre-split chain (excluded imblearn, and
  required equal row counts); a transformer called without `y` made the raw target unrecoverable.
- Docker: `intervene` op in the same worker; container and local agree within 0.002. Image rebuilt.
- CI: `audit-golden` is now a hard gate. **Only run on Windows so far**; the Linux numbers are unverified.
- Not built: nested CV, label permutation, adversarial validation (cut-order items), the
  evidence/claims mapping (deferred with the server wiring until the gate; ADR-013).

## Audit MVP — Week 4, step 1: `edml audit`, report files, exit codes

- `audit/cli.py` (Typer; `edml` console script): `edml audit PATH [--docker] [--json] [--out DIR] [--repeats N]`.
  Exit 0 trustworthy / 1 inflated / 2 unverifiable / 3 audit error. An internal failure is one line and exit 3,
  never a traceback (a traceback from user code or an unpickled object is untrusted text).
- `audit/report/render.py`: `edml_report.md`, `edml_report.html`, `edml_result.json` (schema_version 1) from the
  `AuditResult` alone. Column names are untrusted: HTML via Jinja autoescape plus a `default-src 'none'` CSP,
  Markdown via `md_escape`. Tests inject `<script>`, a link and a code span.
- Deps added: typer, jinja2. `--llm` and the LangGraph graph are the next step; `--no-llm` is the only mode.
- Not yet: reference-pipeline generator, LangGraph graph, LLM nodes + token budget, Jupyter magic, wheel.

## Audit MVP — Week 4, step 2: reference-pipeline generator

- Worker op `describe` returns a validated `PipelineDescription` (public sklearn/imblearn class paths matching a
  strict pattern, scalar params only; non-scalar params listed as `omitted`; composites such as ColumnTransformer
  or a search are reported `undescribed`, never emitted hollow). Pipelines are flattened. Splitters have no
  `get_params`, so their constructor params are read off the instance.
- `report/reference.py` renders `edml_fixed_pipeline.py` by template: every value and column name goes through
  `repr` as a literal; applies only CONFIRMED fixes; validation averages 5 seeds (a single CV run was off by 0.036).
  Data loading is a marked placeholder: the generator cannot recover it from a notebook.
- Found by the end-to-end test (it runs the generated script on the fixture data): holdout metric names
  (`roc_auc_score`) are not `scoring=` strings; a Pipeline as the final estimator was emitted empty; splitters
  crashed `describe`. All fixed. 4 of 5 buggy fixtures land within 0.02; `fit_before_split` is fixture noise
  (see ADR-018) so that test uses a measured 0.035.
- **Security fix (found by the notes sub-agent, not by our tests):** the generator interpolated the source file
  name into the script's docstring via `repr`, which does not escape `"`; a file named `x""";...;"""y.py` ran code
  when someone ran the generated script. `repr` is safe only where the surrounding context is ordinary code, so
  the lesson is to audit every interpolation *site*. The name now appears only in a restricted `#` comment;
  non-finite float params are omitted; four hostile-name tests added. The existing hostile-*column* test had passed
  throughout: it tested the value I had thought of.

## Audit MVP — Week 4, step 3: audit graph, prose-only LLM node, token budget (ADR-019)

- `audit/graph/`: `AuditState` (serializable), `build_audit_graph` — trace → reconstruct → inspect →
  confirm_metadata → intervene → judge → [explain]. `NODE_KINDS` labels every node; only `explain` is LLM.
  In-memory checkpointer; `run_audit` now drives this graph (one pipeline). LangGraph confined to `audit.graph`
  by a new import-linter contract (the old audit-core contract no longer lists it; ADR-019 says why).
- `audit/llm/budget.py`: `TokenBudgetLLM` wraps any `LLMPort`; refuses before calling when the worst case
  does not fit; reserves under a lock; failed calls cost nothing.
- `audit/llm/explain.py`: facts in an escaped `<data>` block, schema-validated reply, one reprompt, soft failure.
  Runs after `judge`; tests assert nothing that decides changes, even if the model obeys an injection.
- CLI: `--llm`, `--llm-budget`, `--ask/--no-ask`; interactive entity-column confirmation via `interrupt`.
  `app/edml.py` is the composition root (the audit core may not import adapters); `edml` script points there.
- Found by tests: the `<` escape was a no-op (`"<"` is just `<`; it needed `"\u003c"`); LangGraph treats a
  bare `Command(resume=None)` as "no value" and crashes, so answers are resumed as a dict.
- Not built: the cell-labelling LLM node (bigger injection surface, no decision depends on it). Not measured:
  explanation quality from a real model (stub only so far).

## Audit MVP — Week 4, step 4: Jupyter magic and packaging

- `audit/magic.py`: `%load_ext app.audit.magic`, then `%audit [path] [--docker]`. With no path it writes the cells
  already run in the kernel (magics and the `%audit` line removed) to a temp script and audits that in a fresh
  process, so it re-executes them and cannot see interactive state. Registered via `register_magic_function`;
  verified against a real IPython shell. The plan wrote `%load_ext edml`; the module is `app.audit.magic` until
  the package is renamed.
- Wheel: `uv build --wheel` is 460 KB with 27 requirements; `edml` console script -> `app.edml:main`.
  **Exit check:** clean venv on Windows (22 s install, audit of `clean` in 22 s) and a clean `python:3.12-slim`
  container on Linux (install + audits of clean / fit_before_split / entity_overlap in 125 s total, same numbers to
  4 decimals: corrected 0.6013 and 0.5716). Both well under the plan's 5 minutes.
- **Not verified:** the "with an LLM" half of the exit check. Ollama is installed and running but has no model;
  `ollama pull llama3.2` (~2 GB) is needed, then `EDML_LLM_PROVIDER=ollama edml audit nb.ipynb --llm`.
- Honest packaging note: the wheel's dependencies include the whole platform (FastAPI, SQLAlchemy, boto3...)
  because `pyproject.toml` has one dependency list. Splitting them into an `audit` core and a `server` extra is
  the right fix before publishing to PyPI, but it touches the platform's install path, which is frozen until the gate.

## Audit MVP — Week 5: the benchmark, and three systems scored

- **33 labelled cases** (25 buggy across 7 families, 8 clean on purpose), a pure scorer
  (`benchmark/score.py`), a regression gate (`benchmark/check.py`, `MARGIN = 0.05`) and the MCP server
  exposing `audit_pipeline(path)`. ADR-020 records the design.
- **edml:** confirmed recall 0.926, precision 1.000, **false alarms 0 of 8**, median corrected-score
  error 0.008.
- **Deepchecks 0.19.1** (its own venv: it breaks on scikit-learn >= 1.6, which the project cannot
  un-adopt): recall 0.370, precision 0.313, **false alarms 7 of 8**, correction error 0.266,
  `estimate_rate` 0.0. It finds what is visible in the rows — POST_OUTCOME 3/4, DUPLICATES 3/3, both
  together 4/4 — and **0/4 on each of FIT_BEFORE_SPLIT, RESAMPLE_BEFORE_SPLIT, ENTITY_OVERLAP and
  TIME_ORDER_VIOLATED**, because it inspects data and not the order of steps. That is a property of the
  tool, not a stingy mapping, and the write-up says so. The number that matters is the false-alarm rate:
  7 of 8 clean pipelines get `DROP_COLUMN: CONFIRMED`, so the same finding comes back on sound and
  flawed pipelines alike, with no corrected score attached.
- **Two harness bugs, both of the same shape — a failure that reads as a result.**
  1. `EDML_DEEPCHECKS_PYTHON` was documented as a relative path with forward slashes, which Windows
     `CreateProcess` rejects (`WinError 2`) for a *relative* executable; absolute-with-forward-slashes
     launches fine, so **absoluteness** is the operative property and the backslashes `resolve()`
     produces are a side effect. All 33 cases failed, and because `score.py` counts an errored case as
     no detection, the run produced a complete-looking `_score.json` in which Deepchecks appeared to
     have missed everything. Fixed with `_interpreter()` (`resolve(strict=True)`) plus
     `HarnessMisconfigured`, re-raised past `predict`'s catch-all: the catch-all is right for a bad
     notebook and wrong for a bad harness, and without its own type the guard is swallowed 33 times.
  2. The frontier baseline hit Groq's 8000 TPM free-tier cap and 22 of 33 cases came back 429. Same
     failure shape. `frontier_system.complete` now waits out a throttle with bounded backoff — the
     adapter already classifies 429 as `LLMUnavailableError`, its own word for retryable, so the
     *policy* belongs in the caller and not in the production adapter, where it would change the graph's
     behaviour too.
- **The lesson, and it is the week's real finding:** an error is not neutral under this scorer, it is
  *rewarded*. A crashed clean case contributes no CONFIRMED flag, so `false_alarm_rate` and
  `confirmed_precision` both improve while `confirmed_recall` cannot move at all (clean cases never
  increment `planted`). Four of the six gated metrics move the good way when a system fails more. That
  is why `error_rate` is gated and not merely reported, and why Deepchecks went into `baseline.json`
  even though it is a comparator and not the product: a future sweep with a broken interpreter now
  fails CI instead of reading as a bad result for someone else's tool.
- Honest limit on the frontier baseline: the model is `openai/gpt-oss-120b` via Groq, which is what the
  available key reaches. It is a strong open-weight model and **not** the strongest hosted model, so the
  write-up must name the model rather than claim "a frontier model", and the comparison is open to being
  re-run against a stronger one.

### Week 5, the frontier baseline — and the result that reframes the pitch

`openai/gpt-oss-120b` via Groq, strong prompt, notebook source plus the reported score, no execution.
All 33 cases, `error_rate` 0.0.

|                         |   edml | frontier | Deepchecks |
| ----------------------- | -----: | -------: | ---------: |
| confirmed_recall        |  0.926 |  **0.926** |      0.370 |
| confirmed_precision     |  1.000 |    0.893 |      0.313 |
| false_alarm_rate        |  0.000 |    0.000 |      0.875 |
| correction_error_median |  0.008 |  **0.139** |      0.266 |
| estimate_rate           |  1.000 |    1.000 |      0.000 |
| median_seconds          |   28.2 |      1.8 |       38.9 |

**The model matches us on detection, exactly: 0.926 against 0.926, with zero false alarms on the eight
clean cases.** It reads code, so unlike Deepchecks it sees fit-before-split (4/4), resample-before-split
(4/4) and shuffled time order (4/4). "Can't a frontier model just find these?" has an honest answer and
it is **yes**. Pretending otherwise would not survive the first reviewer who tried it.

Where it fails is the number, and it fails in one direction:

- Median signed error **+0.139**, mean **+0.172**.
- **25 of 25 estimates are too optimistic. Not one is too low.** 18 of 25 are off by more than 0.10.
- The estimates are round two-decimal guesses — 0.88 appears four times — not measurements. On
  `entity_bc_b` it says 0.88 against a true 0.611; on `smote_bc_b` 0.95 against 0.673.
- `estimate_rate` 1.0: it never declines to answer. It produces a confident number every time, and that
  number is reliably closer to the inflated claim than to the truth.

edml's two failures are the opposite shape: on `post_bc_subtle` and `entity_digits_a` it detects nothing
and **returns the claimed score unchanged** — it abstains rather than inventing a correction. Those two
cases are the whole of its 0.008 median error being beaten.

**So the pitch is not "we find leaks a model cannot."** It is: *a model will tell you something is wrong,
and then tell you a reassuring number it has no way to know. Every single time, the number is too kind to
the result.* That is the claim ADR-018's measured interventions exist to replace, and the benchmark now
quantifies it rather than asserting it.

Honest limits: this is one open-weight model at temperature 0, one prompt, one attempt per case, on our
own synthetic fixtures where the planted bug is the only bug. A stronger hosted model may estimate
better; the write-up names the model instead of saying "a frontier model". The three unplanted CONFIRMED
flags are all ENTITY_OVERLAP cases called `DEDUPLICATE_THEN_SPLIT` — it saw repeated rows and reached for
the wrong fix, which would not have corrected the leak.

### Week 5, the spread — detection is not the moat, and the gate still has not been passed

ADR-020's limits require a nondeterministic baseline to be run several times with the spread
reported. It had been run once. Three runs now (`benchmark/spread.py`, `run.py --label`):

| metric | run 1 | run 2 | run 3 | range |
| --- | --- | --- | --- | --- |
| confirmed_recall | 0.9259 | 0.9259 | **1.0000** | 0.0741 |
| confirmed_precision | 0.8929 | 0.9259 | 0.9643 | 0.0714 |
| correction_error_median | 0.1392 | 0.1887 | 0.1688 | 0.0495 |
| **optimistic_rate** | **1.0000** | **1.0000** | **1.0000** | **0.0000** |

- **The model beat edml on detection once, perfectly** — 27 of 27, every family 4/4 — against
  edml's deterministic 0.9259. 30 of 33 cases are answered identically every run; all three that
  move are `ENTITY_OVERLAP`, where it wavers between `DEDUPLICATE_THEN_SPLIT` and `GROUP_SPLIT`,
  seeing the repeated rows but not settling on which fix they imply.
- **The optimism is perfectly stable: 75 estimates out of 75, across three runs, above the true
  score. Not one too low. Range 0.0000.** It is now the single most stable number in the
  benchmark — more stable than its own recall. `correction_bias_median` equals
  `correction_error_median` to four places in every run, which is not a bug: |x| = x when every
  error is positive, so the two columns being identical *is* the evidence of one-sidedness.
- **So detection is withdrawn from the gate** (ADR-021's amendment), not relaxed. On finding
  these flaws a frontier model is at least as good as this tool and sometimes better. That has to
  be said in those words in the README and the write-up; a single run let it be called a tie, and
  three runs do not.
- **An error of mine, recorded:** the first amendment required edml's optimistic share to sit
  "within 0.40–0.60" and claimed that was measured-minus-margin against a measured 0.640. 0.640 is
  not inside 0.40–0.60. Rather than widen the band, the sub-clause is withdrawn: a *count* of
  which side the errors fall on is the wrong instrument for a system whose errors are ±0.008,
  because the sign of a near-zero error is near a coin flip. Median bias (+0.0010) is the measure
  of unbiased; the count stays where it is decisive, on a baseline sitting at 1.0000.
- **The gate is not passed.** Clause 3 — three real notebooks with a verified inflation — is
  untouched and unmet, and no notebook has been audited. Every version of this criterion has
  failed, and the current one fails on the clause that was never amended.

## Audit MVP — Week 6: the real-notebook pipeline, and the gap six golden fixtures could not show

- **`realworld/`**: a provenance manifest (id, page url, raw url, author, licence, sha256), a
  hash-pinned fetch that refuses to write bytes whose pinned hash no longer matches, a
  **Docker-only** audit with no flag to disable it, candidate discovery against the GitHub API,
  and a verification worksheet (`docs/benchmark/real-notebooks.md`). Notebooks are never
  committed — someone else's work under someone else's licence — so `realworld/cases/` is
  gitignored and the hash is what makes a rerun reproducible. 28 tests, all offline.
- **The method is the deliverable.** Repositories are chosen *before* any notebook is read
  (`realworld/REPOS.md`), every `.ipynb` is listed, a mechanical filter decides which can run
  here, and every one that passes is audited. Nothing is dropped for looking clean or kept for
  looking buggy: selecting on a suspicion of flaws would make a measured inflation rate
  meaningless, which is the one thing this sample exists to produce.
- Selection yielded **8 auditable notebooks of 127 candidates**, from 3 authors, below the plan's
  20–30. Reported as 8 rather than loosened to reach a number: each loosening tried re-admitted
  notebooks with no claimed score to inflate.

### The finding: the trace image never installed matplotlib

All eight notebooks returned **UNVERIFIABLE with `ModuleNotFoundError: No module named
'matplotlib'`**. The audit never started on any of them.

The image was already *configured* for matplotlib — `MPLBACKEND=Agg` and `MPLCONFIGDIR=/tmp/mpl`,
under a comment reading "the kernel, matplotlib and Jupyter need somewhere writable" — while the
package was never in the pip list. It stayed invisible because **the six golden fixtures are
notebooks this repository generates, and none of them plot.** The trace runner was proven to work
on inputs that never exercised the one library nearly every real notebook imports, so three weeks
of green `audit-golden` could not have caught it. Phase 12.5's lesson exactly: both halves true,
the seam between them untested.

Fixed with matplotlib and seaborn plus a **build-time** check that imports them, selects Agg and
draws a figure, so a future removal fails the build rather than producing a run of silent
UNVERIFIABLEs. No new capability: still `--network=none`, read-only rootfs, non-root 65534,
`--cap-drop=ALL`.

### Five harness limitations that each arrived disguised as a result

This is the week's real lesson, and it kept recurring:

1. A relative interpreter path made **Deepchecks** appear to miss all 33 benchmark cases.
2. Groq's 8000 TPM cap made the **frontier model** appear to find nothing — while *improving* its
   precision metrics, because an errored case contributes no CONFIRMED flag.
3. The trace image has no TensorFlow, so deep-learning notebooks would have "failed the audit".
4. `--network=none` means a notebook that downloads its data cannot run — it is self-contained on
   a laptop and not self-contained where it has to run.
5. No matplotlib, above.

Each would have understated a system's ability for a reason that was never about that system.
`error_rate` as a *gated* metric is the only structural defence, and the reason it must be gated
is that **an error is not neutral under this scorer — it is rewarded**: a crashed clean case
removes a false alarm, so four of the six gated metrics move the good way when a system fails more.

### Two misdiagnoses of my own, recorded

Both committed before being caught, both corrected in the log (`ffa310b`, `804ad35`): a claim
that the code-cells-only classifier fix had caught two notebooks admitted on a metric they never
call (both call `classification_report`), and a claim that the Docker build failed on a pin
conflict (it failed on a DNS error that the output stated five times). Same cause each time — a
plausible structural explanation reached for instead of reading the error to the end. Also:
`docker build -q … | tail -5` reports exit 0 when the build fails, because a pipeline's status is
the last command's.

### Not fixed, because it is not ours to fix

`machine-learning-book-ch03` fails on `No module named 'python_environment_check'`, a repo-local
sibling file. Auditing a lone `.ipynb` divorced from its repository cannot satisfy sibling
imports. That is a real limit of the single-file model and belongs in the write-up.

---

## Week 6, second session — the image got built, and the real notebooks finally ran

### The image

The matplotlib fix of `bd413ff` is **verified**: `plotting ok` from inside the image, and
matplotlib/seaborn/sklearn/pandas/numpy/packaging/ipywidgets all import under the real sandbox
flags (`--network=none --read-only --user 65534 --cap-drop=ALL`, fresh tmpfs). Three builds
failed first, and only measurement settled why:

| Measured | Result |
| --- | --- |
| Host → PyPI | **2.6 MB/s** |
| Container → PyPI, numpy 19.2 MB, default bridge | **failed**, `ReadTimeoutError` at 71 s |
| Container → PyPI, same file, bridge at MTU 1400 | **836 s** |
| Host → 61 wheels, all of them | **44 s** |

Small metadata requests over the same path succeed, which is exactly why three builds each died
at a *different* package and read as three different problems. Container networking was never the
hypothesis until the host was timed against it.

So the wheels are fetched on the host into `deploy/wheels` (gitignored — third-party binaries
under their own licences, and this repo does not redistribute, the same rule `realworld/`
follows). Full build now **36 s** from cold, 4 s warm. Two traps worth keeping:

* **`PIP_FIND_LINKS` alone does nothing useful.** With `/wheels` fully populated, pip read
  pandas' *metadata* from the local wheel and then downloaded the 12.4 MB wheel anyway at
  20.6 kB/s — and the log read as though vendoring were in use throughout. A find-links candidate
  and an index candidate are equals. `deploy/install-pinned` switches to `--no-index` when a wheel
  is present: **authoritative or absent, never merely available.** A vendoring step that appears
  to work and does nothing is worse than none, because it removes the symptom.
* **`pip download --platform` does not change environment-marker evaluation.** A Windows host
  silently omits `pexpect`/`ptyprocess` (`sys_platform != "win32"`), so the vendor set was quietly
  incomplete and fell back to the network — the failure it was meant to remove. Verified instead
  by resolving the whole set offline in a container with `--network=none`.

### Three defects found by running strangers' code, all of them ours

1. **`/input` is read-only and nbclient runs a notebook in its own directory**, so
   `plt.savefig("images/fig.png")` — the most ordinary line in a real notebook — died with
   `OSError: [Errno 30] Read-only file system: 'images'`. Three of eight were recorded
   UNVERIFIABLE for a property of our mount. `container_entry` now stages `/input` into the tmpfs
   and runs there; *copied*, not just `chdir`-ed, because a notebook may read a sibling by
   relative path **and** write one, and moving the cwd alone fixes the write while breaking the
   read. `handson-ml3-04` went from 2.8 s to 113 s and ran to completion.
2. **`MPLCONFIGDIR=/tmp/mpl` could never exist**, because the sandbox mounts a fresh tmpfs over
   `/tmp` after the image is built. matplotlib printed `not a writable directory` on **stdout** on
   every audit — the same stdout `identify_claimed_score` parses the claimed score out of — and
   rebuilt its font cache each run. A library writing into the channel a measurement is read from
   is a correctness problem, not cosmetics.
3. **`fetch_*` is not self-contained.** `discover.py` matched `(load|fetch|make)_[a-z_]+\(` as
   needing no network while `NEEDS_NETWORK` named only `fetch_openml`, so
   `fetch_california_housing` and `fetch_lfw_people` were admitted and then failed with
   `URLError: Temporary failure in name resolution` — UNVERIFIABLE **against the notebook**, for a
   download our own classifier had promised was absent. scikit-learn's convention says it plainly:
   load is bundled, fetch is remote. seaborn's `load_dataset` goes with them despite the name.

Plus one in the module written to prevent exactly this: **`pkgutil.iter_modules()` does not list
namespace packages**, so `realworld/available.py` reported `mpl_toolkits` missing from an image
where `import mpl_toolkits.mplot3d` works. The guard against harness errors being recorded against
notebooks was producing one.

### One judgement call, stated plainly

`app/audit/trace/compat.py` aliases the bundled seaborn style names matplotlib renamed in 3.6 and
removed in 3.8. Three notebooks died on `plt.style.use("seaborn-whitegrid")` before reaching a
model, one after reporting a 0.96 this tool could have checked.

This is **not** ADR-014 rewriting: the notebook is untouched, and the names are matplotlib's own,
withdrawn after our pin was chosen. The safety argument is that a style picks colours, fonts and
grid lines, so no aliased name can move a split, a fit or a metric — and the alias list is closed
to that one rename, so it cannot introduce a name matplotlib never had. A notebook needing a
removed *function* still fails, and should, because that could move a number.

### The result on eight real notebooks

**Two ran to completion. One produced the first real finding on a stranger's code.**

| Notebook | Verdict | Claimed | Why |
| --- | --- | --- | --- |
| handson-ml3 04 training linear models | UNVERIFIABLE | 0.8314 | no estimator fitted between the split and the metric |
| PythonDataScienceHandbook 05.03 | UNVERIFIABLE | 0.8973 | **NESTED_CV**: the claimed score is `GridSearchCV.best_score_` |
| handson-ml3 05 SVM | UNVERIFIABLE | 0.9778 | `fetch_california_housing` — network |
| PythonDataScienceHandbook 05.02, 05.07 | UNVERIFIABLE | — | network |
| handson-ml3 06 decision trees | UNVERIFIABLE | — | `graphviz` needs the `dot` binary |
| machine-learning-book ch03, PDSH 05.08 | UNVERIFIABLE | — | repo-local sibling imports |

The 05.03 result is worth the week on its own: the notebook's headline number **is** a search's
own `best_score_`, a textbook selection-on-the-validation-fold inflation, and the tool said so and
then honestly declined to put a corrected number next to it. UNVERIFIABLE with a named finding is
the behaviour this project exists to argue for — but it is **not** a CONFIRMED inflation, and
ADR-021 clause 3 asks for three of those.

### Gate clause 3: not met, and now precisely characterised

`docs/benchmark/real-notebooks.md`: **8 audited, 0 CONFIRMED, 0 human-verified.**

The binding constraint is the sample, and it is not the image. Of 127 notebooks discovered from
five repositories, **99 have no train/test split or cross-validation at all** — no protocol to
correct, nothing to measure — and 8 more claim no supervised score. Four books and a beginner
curriculum spend most of their notebooks on NumPy, pandas and plotting. Nineteen candidates
survived, and eleven of those download their data.

Two responses, both at the repository level so the method survives (`realworld/REPOS.md`):
five more repositories chosen for split-and-metric density and a practitioner register, written
down **before** any of their notebooks was read; and **ADR-022**, which pins the data for the four
`fetch_openml` cases without touching user code — scikit-learn already separates where data lives
(`SCIKIT_LEARN_DATA`) from what the notebook asks for. The seven `read_csv("https://…")` and
`urlretrieve` cases are **not** recoverable and ADR-014 settles them: editing a URL out of
someone's cell is rewriting their pipeline.

Selecting individual notebooks to raise the number would destroy the one property this sample
exists to produce. The count stays 0 until the wider pool is discovered and audited.

---

## Week 6, third session — ADR-022 implemented and verified; a real gap found and corrected

### ADR-022, actually working now

Implemented and verified against the real container, not just unit-tested. The mechanism
(`container_entry._stage_sklearn_data`, `.sklearn-data/` riding the read-only `/input` mount,
copied into `SCIKIT_LEARN_DATA=/tmp/sklearn-data` on the writable tmpfs) works exactly as
designed. Two real bugs found only by running it for real, neither visible from reading the
code:

* **Cache-key mismatch.** The pre-fetched cache used `fetch_openml('mnist_784', version=1)`;
  all four real notebooks call `fetch_openml('mnist_784')` with no version, which scikit-learn
  caches under a *different* key (`status/active` vs `data_version/1`). A miss falls through
  to the network and presents as a plain `URLError` — indistinguishable from "the mechanism
  doesn't work" until you read the exact call signature. Re-fetched matching the real call.
* **Fixture-scale resource limits.** `handson-ml3-03-classification` (MNIST, 70000×784) died
  with "the kernel died" at the platform's 2048 MB default, then ran to 904.5s against the
  900s default once memory was fixed. `realworld/audit.py` now runs real notebooks at 4096 MB
  / 3600s; the platform default is untouched.

Also fixed: `discover.py` built the raw URL by string concatenation, so a path with a literal
space (`WillKoehrsen/Data-Analysis`'s `"Facts/Blame Plotting.ipynb"`) broke the fetch and was
recorded as "could not fetch" — not a fetch failure, a URL-construction bug. Percent-encoded now.

### The one missing Check, built

`suggest_columns`, a new LLM graph node between `inspect` and `confirm_metadata`/`intervene`,
suspects a column by *name* (no sample values — a stated scope reduction, since this node runs
in the parent process and only has column names from `PipelineTrace.events`, never the capture
artifact). Same guardrails as `explain.py`: delimited `<data>` block, a suspected name not in
the real columns is dropped not trusted, output is a SUSPECTED candidate only — only a
DROP_COLUMN intervention can confirm it. 22 new tests.

### A real gap in "Phase A complete," found while chasing a blocked finding

Chasing PythonDataScienceHandbook 05.03's `NESTED_CV` hypothesis (its claimed 0.8973 is
`GridSearchCV.best_score_`) into why it can never become CONFIRMED surfaced something the
last two sessions' "100%" status missed: **`graph/build.py`'s `TESTABLE` set implements six of
the twelve allow-listed `InterventionKind`s.** `NESTED_CV`, `REPEATED_CV`, `BASELINE_RUN`,
`RIGHT_METRIC`, `LABEL_PERMUTATION` and `ADVERSARIAL_VALIDATION` have no executor at all — a
hypothesis of any of those six kinds always reports `_untested`, never CONFIRMED or SUSPECTED.

The six golden fixtures never caught this, and it is worth saying plainly why: they were built
to exercise five of the six *implemented* kinds (plus the clean case), and none of the six
missing ones, so the Phase A gate passed truthfully without that gap ever being exercised.
**The lesson is the same one Phase 12.5 already named: a green gate proves what it tests, not
what it was meant to test.** `02 transition MVP plan.md`'s Week 3 checkbox is corrected in
place rather than left wrong.

Not attempted this session: implementing NESTED_CV properly needs new capture/reconstruction
support, not only a new executor entry — `reconstruct/plan.py` refuses to build a plan at all
once the claimed metric is a search's own score. A rushed statistical procedure here is
exactly the risk CLAUDE.md §4.5 names; it is recorded as scope, not quietly built.

### Real-notebook sweep: still 8 auditable, not 12 — a correction within the same session

Four `fetch_openml` notebooks were reclassified `self_contained` after ADR-022, on the
assumption that pinning the OpenML cache was the only thing standing between them and a
complete run. Running all four under the raised limits disproved that:

* `handson-ml3-03-classification` — no longer `URLError`, but still "the kernel died" at
  1272.8s (resource exhaustion), before reaching the notebook's later Titanic/spam exercise
  cells, which also call `urlretrieve` for unrelated downloads this ADR never pins.
* `handson-ml3--learning-and-random-forests` — still `URLError`, on `urlretrieve` for a
  housing-style tarball, a download ADR-022 was never meant to cover.
* `handson-ml3-08-dimensionality-reduction` — still "the kernel died."
* `handson-ml3-09-unsupervised-learning` — still `URLError`, on `urlretrieve` for the Olivetti
  faces dataset or a ladybug PNG, same story as above.

Reverted all four to `needs_network` in `notebooks.json` and corrected ADR-022's status line
to say so plainly. **Net real yield of ADR-022 so far is zero additional auditable real
notebooks** — the staging mechanism is proven (the `fetch_openml` call itself now succeeds
inside the container), but every notebook it was tried against needs something past that to
actually finish. The count stands at 8 self-contained real notebooks, not 12. Caught inside
the same session rather than left to stand, because the first version of this entry (now
corrected) and ADR-022's first status line both said "verified end to end" on the strength of
one extracted score, without checking whether the rest of the notebook could ever run.

---

## After the gate (2026-12-10 → 2026-12-17) — the Kaggle pilot

ADR-023 failed the week-6 gate on clause 3 (0 verified inflations on real notebooks). At Sri's
direction, clause 3 was then given a second, pre-registered chance on Kaggle notebooks
(`docs/benchmark/kaggle-pilot.md`, sampling rule fixed before any notebook was pulled). Each
change below was driven by a real notebook and checked against the 33-case benchmark, which
never changed (0 differences in every rerun).

- **Trace image:** LightGBM, XGBoost, Optuna, CatBoost, jinja2; Kaggle's `/kaggle/input`
  layout, so notebooks run unmodified. The analysis container runs with `--workdir /tmp`
  (CatBoost writes `catboost_info/`).
- **Verdict policy:** a score drop alone can no longer CONFIRM a dropped column — it needs a
  person (ADR-018, 2026-12-10; it rejected a real false INFLATED on `Weight`, twice). Any
  UNVERIFIABLE finding now blocks TRUSTWORTHY (ADR-018, 2026-12-16).
- **Reconstruction:** the claimed CV call (not the first), metric kwargs (`multi_class`,
  `average`, `pos_label`) captured and allow-listed, hand-written fold loops and per-target
  means (ADR-024), post-split resampling replayed.
- **Steps assigned into the frame (ADR-025):** `df[c] = enc.fit_transform(df[c])` loses
  fingerprint lineage; the sandbox now links such steps to the model's columns by value.
  Its first version produced a **false CLEARED** on a real notebook (only the label encoder of
  TF-IDF → `.toarray()` → randomized PCA + encoders moved; change exactly 0.0000). Fixed the
  next day: a partial move is UNVERIFIABLE, the refit uses whichever of `fit_transform` /
  `fit`+`transform` reproduces the user's columns, densified links are followed, and steps
  whose output went to another traced call are not candidates.

**Result, 11 Kaggle candidates:** 7 replay their claimed score exactly; 4 TRUSTWORTHY,
7 UNVERIFIABLE, **0 INFLATED**. Clause 3 is still unmet, so ADR-023 stands. The remaining
blockers are library-version drift (2), nothing to check (2), `Weight` needing a person (2) and
the capture's 50M-cell budget (1).

Commands (each regression):

```
uv run pytest tests/unit -q                                   # 683 passed
uv run pytest tests/acceptance/test_audit_golden.py -q        # 23 passed
uv run pytest tests/integration/test_docker_*.py -q           # 22 passed (needs Docker)
uv run python -m benchmark.run edml --label edml-new --fresh  # diff against results/edml
```

---

## Clause 3 retried (2026-12-17) — ADR-026, ADR-027, ADR-028: the gate passes, with its bias stated

**Outcome.** ADR-026's pre-registered second sample (top-voted notebooks on the stroke and telco
churn datasets, pre-screened for resampling before the split) gave **3 verified INFLATED, 1
TRUSTWORTHY, 12 UNVERIFIABLE** out of 16. Clause 3 is met; ADR-028 records it, and ADR-023's
clause-3 failure is superseded. Selection bias and post-seen fixes are stated in ADR-028's first
paragraph and in `docs/benchmark/kaggle-smote-sample.md`.

**Built and fixed on the way (each tested in Docker, benchmark 0 diffs in 34 files):**

- `60e7d29` Kaggle notebooks that read `../input/<slug>/` run from `/tmp/kaggle-working` with
  `/tmp/input` linked (7 of 16 failed on it). The capture is written by a hidden final cell
  while the kernel is alive, not only by `atexit`, which Jupyter could kill mid-write (one
  notebook lost its capture); a capture that cannot be written leaves `capture_error.txt`.
- `66ec626` ADR-027: a legacy trace image (Python 3.11, scikit-learn 1.1.3, seaborn 0.11.2)
  from the same Dockerfile, used by `DockerEnvironments` only when a notebook does not run to
  completion in the current one; 10 of 16 had failed on removed library APIs. Found while
  building it: in that image the hooks traced **no sampler**, because imblearn 0.10's estimator
  listing imports pytest and the failure was suppressed; a notebook oversampling every row came
  back TRUSTWORTHY. Fixed in the hooks, and the image build now fails unless one leak-carrying
  method per library is wrapped (verified to fail with the old hooks). plotly pinned to 5.x.

**Commands.**

```sh
docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:legacy \
  --build-arg PYTHON_VERSION=3.11 --build-arg REQUIREMENTS=deploy/trace-requirements-legacy.txt .
uv run pytest tests/unit -q                                  # 692 passed, 4 skipped
uv run pytest tests/acceptance/test_audit_golden.py -q       # 23 passed
uv run pytest tests/integration/test_docker_*.py -q          # 28 passed (both images)
uv run python -m benchmark.run edml --label edml-new --fresh # 0 diffs vs benchmark/results/edml
```

**Open.** The next destination is Sri's decision (CLAUDE.md §12). If the audit continues, the
backlog is measured: ADR-028's 12 UNVERIFIABLE reasons, and nitinchoudhary012's
`ColumnTransformer` fitted on every row that the audit did not report (undiagnosed).

---

## 2026-12-19 — the preprocessing miss fixed; a fresh sample of recent notebooks (ADR-029)

- `a4ca244` A transformer fitted on every row **before an oversampler** was dropped from the
  hypotheses and the plan, because "every row" meant the split's row count and the oversampler
  changes it (`full_data_rows`, shared by `inspect/structural.py` and `reconstruct/plan.py`).
  nitinchoudhary012 re-audited: that move is CLEARED (−0.0015), the resampling stays CONFIRMED.
- `ed27136` ADR-029 pre-registered before listing: recent notebooks (last run since 2026-09-20)
  on the stroke and telco datasets, same screen as sample 2, **frozen code** (`a4ca244`).
- Sample 3 (`docs/benchmark/kaggle-recent-sample.md`): 270 recent notebooks listed, **1 in 269
  resamples before splitting**, 104 use class weights instead; 145 read Kaggle's new
  `/kaggle/input/datasets/<owner>/<slug>/` paths. One notebook audited; on frozen code it was
  UNVERIFIABLE because of an edml bug.
- `3980195` That bug: under the hooks, parallel work (`StackingClassifier(n_jobs=-1)`, any scorer
  built from a metric) failed with "Could not pickle the task", because each module held its own
  wrapper and pickle fell back to by-value. One shared wrapper per function now. After the fix the
  notebook is INFLATED (0.9089 → 0.8369, drop 0.073, CI [0.063, 0.083]), reported separately from
  the frozen verdict.

Regression at `3980195`: unit 695, golden 23, Docker 29 (both images), benchmark 0 diffs in 34.

## 2026-12-20 — agent-written ML code on GitHub, a static scan (ADR-030)

- `2ac644b` pre-registration; `dad656c` scanner (`realworld/leak_patterns.py`); `4ede4f5`
  collector (`realworld/agent_scan.py`, via the `gh` CLI, nothing committed but repo/sha/path).
- `b196011` amended the keywords before any result: generic words ("model", "classifier") found
  0 qualifying files in about 145 commits; library names find ML code.
- `847bc06` `tests/realworld/test_audit_memory.py` had been failing since ADR-027 (limits moved
  inside `DockerEnvironments`); `tests/realworld` was outside the regression set. Now it is in.
- `7029464` the collector waits out GitHub's hourly limit instead of failing after about 10 min.
- Result (`docs/benchmark/agent-code-scan.md`): 300 files per group. Only RESAMPLE (0.91) and
  UNSUPERVISED_STEP (0.75) cleared the 0.7 precision bar. Hand-verified, agent 4/300 vs recent
  human 3/300 for transformer-before-split, 0 vs 0 for resampling; pre-ChatGPT code worse on
  both. The raw 4.0% vs 1.0% (p = 0.033) was a scanner artifact: precision on agent flags was
  4/12, because agents write scalers inside classes and Pipelines.

## 2026-12-20 — ADR-031 and ADR-032: beyond textbook leaks, and audits with real data

- `f688005` ADR-031 pre-registered four patterns; `ff66890` results: verified per 300 files, agent 3,
  recent human 5, pre-ChatGPT 12. The collector now caches files (rescan 37 s vs a 4 h collection).
- `d29f7ab` ADR-032 pre-registered; `2ae84e8` amended before any audit (`__future__` was "missing" in
  `available.json`'s probe; repo-local modules are now copied).
- 31 GitHub cases audited, 4 in parallel (36 min vs 104 min sequential). Two verified INFLATED, both
  duplicate rows across the split. Two edml bugs fixed after the run: `_can_tell_rows_apart` in
  `analysis/data_checks.py`, and staging links files over budget instead of stopping
  (`trace/container_entry.py`). Regression: 825 + 23 + 29 passed; benchmark identical except timing.
- Not done: the GPU was asked for; none of this is GPU work (GitHub API limits, text scans, and
  scikit-learn, which has no GPU path; a GPU run would also fail the 0.005 replay check).


## 2026-12-20 — ADR-033 and ADR-034: the whole repository in the sandbox, and agent repositories' entry points

- `0113ad7` ADR-033 built: `edml audit X --docker --root DIR` mounts a filtered snapshot of the
  repository (`trace/snapshot.py`: no `.git`, `.env*`, keys, symlinks; 200 MB / 20,000-file caps,
  refused rather than partial; deleted after each run). Scripts run from the root and notebooks
  from their own folder, with the repository after `/app` on `PYTHONPATH`.
- `682d24b` ADR-034 pre-registered, with its harness `realworld/entry_audit.py`. `acfc688` fixed a
  build crash on a path over Windows' 260-character limit; the build now resumes.
- `8e7da85` fixed two gaps the first 17 audits exposed:
  - `python -m` put a repository's own `app/` ahead of edml's; it now runs with `-P`, and the
    kernel imports edml with the notebook folder off `sys.path`;
  - the analysis container gets a code-only, read-only copy of the repository, so classes the
    repository defines can be unpickled.
  Regression: 872 + 23 + 35 passed; benchmark identical except timing.
- Result, 40 per group: verified INFLATED A 1, B 0, C 0, which is duplicate hotel bookings
  (0.852→0.781). 13 TRUSTWORTHY, all verified. 68% of agent-marked repositories hold no
  runnable pipeline (B 51%, C 26%). `docs/benchmark/entry-audit.md`.

## 2026-12-20 — ADR-035: follow the caller, so models trained inside functions are audited

- Why "no claimed score" in agent repositories: 7 of 11 entry points were library modules that
  run nothing; 3 printed only `classification_report`; 2 have no sklearn metric.
- `f3611a9`: `classification_report`'s accuracy row is a claim (recorded as `accuracy_score`;
  nothing claimed when weighted, label-restricted or multilabel). Regression: 875 + 23 + 35;
  benchmark identical.
- `4464559`: `app/audit/entry_points.py` does static caller-following with `ast`, and
  `edml audit FOLDER --docker` uses it. ADR-035 was pre-registered before the re-screen.
- Result: agent repositories with an entry point 64 → 105 of 220; auditable A 3 → 5, B 7 → 12,
  C 4 → 4; INFLATED A 1, B 1 (both previously verified); 19 TRUSTWORTHY all verified.
- Follow-ups: a repository's own `app` package collides with edml's (1); argparse-required entry
  points (3); network missed by the screen (5); `tabulate`/`openpyxl`/`fastparquet` (3).

## 2026-12-20 — Serving: the follow-ups, three install bugs, and `edml setup` (ADR-036)

Focus moved from benchmarking to serving (Sri's choice). What is set aside is in `docs/backlog.md`.

- `e600b3b`: the ADR-035 follow-ups.
  - Entry points that need command-line arguments are ranked last and never run.
  - `tabulate`, `openpyxl` and `fastparquet` are pinned in both images.
  - `trace/repository_app.py` merges a repository's own `app` package with edml's (repository
    folder first on `__path__`, its `__init__` run lazily, `app.audit` never merged), both in
    user code and in the analysis worker.
- `263c753`: three bugs found by installing edml in a fresh venv and auditing from outside the
  repository.
  - Staging walked a project's `.venv` and stalled for 10+ minutes; it now prunes the snapshot's
    `DENY_DIRS`, and the audit takes 28 s.
  - The audit graph's checkpointer now allows exactly edml's state types, so the terminal no
    longer shows a dozen serializer warnings.
  - `--docker` without Docker or the image now fails up front with the build command, instead
    of producing an UNVERIFIABLE verdict that blamed the notebook.
- `cf78ffd`: `edml setup` (ADR-036). The wheel force-includes the Dockerfile, pins and installer
  from `deploy/`, and the command builds both images from the installed package; `--wheels DIR`
  covers offline machines. Verified in a fresh venv with both images untagged.
- Regression: 901 + 23 + 37 passed. One Docker test is known to be flaky (backlog), and the
  benchmark is identical.
