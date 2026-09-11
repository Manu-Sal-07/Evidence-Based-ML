# Phase 4 — Deterministic profiling, findings, caching

Revision notes from the week-4 session (2026-09-12). Format per `CLAUDE.md` §11:
Concept → Where it appears → Interview answer → Common mistakes → Related questions.

---

## 1. A cap check that was itself the denial of service

**Concept.** A resource limit is only a limit if evaluating it is cheaper than the
thing it guards. Otherwise the check *is* the attack.

**Where it appears.** `src/app/ml/profiling.py`, `_check_header_width_cheaply`.
The first implementation used `pd.read_csv(path, nrows=0)` — "just read the
header" — to count columns. Measured: on a 200,000-column header that call did
not return within 60 seconds, because pandas still constructs an Index and a
block manager per column. The file was under 2 MB. Replaced with a raw byte scan
of the first line that counts separators before any parser touches the file, and
`tests/security/test_profiling_limits.py::test_pathological_csv_rejected` asserts
the **elapsed time** so the parser-based version cannot be reintroduced silently.

**Interview answer.** "Our threat model calls out a pathological-shape CSV: a
small file that declares millions of columns, where the blow-up is in the shape
rather than the size. The first cap check used pandas to read just the header,
which turned out to take over a minute on a 200k-column file — so the check
written to prevent a DoS was performing one. We replaced it with a byte-level
scan that counts separators before the parser sees the file, and the test asserts
elapsed time, not just the rejection."

**On the deliberate inaccuracy.** Counting raw commas over-counts when a quoted
header field contains one (`"first, last"` counts as two). That direction is the
safe one: over-counting can only ever *reject* a file the real parser would have
accepted, never accept an adversarially wide one. Zero false negatives on the
security property; the cost is a hypothetical legitimate header with 4,096+
quoted commas.

**Common mistakes.**
- Assuming "read only the header" is cheap because it reads few bytes. Cost here
  is proportional to the number of columns, not bytes.
- Writing the test to assert only that an exception was raised. The original
  version *did* raise — after 60 seconds. The timing assertion is the test.
- Claiming the performance problem without measuring it. This one was measured.

**Related questions.** Why does an allow-list beat a deny-list for file types, and
why is CSV the case where you cannot have one? What else in this repo asserts on
elapsed time? (`tests/unit/test_api_edge.py`, the `/readyz` connect-timeout guard
from week 1 — same pattern, same reasoning.)

---

## 2. Authorization must run before the cache, not after

**Concept.** A cache placed above an authorization check converts a correct 404
into an intermittent data leak — one that is invisible to any test suite starting
from a cold cache.

**Where it appears.** `src/app/api/routes/profiles.py::get_profile` calls
`service.authorize(...)` unconditionally, *then* consults Redis.
`tests/integration/test_profiling_flow.py::test_a_cached_profile_is_still_not_readable_by_another_user`
deliberately warms the cache with the owner's request before the attacker's.

**The bug this prevents, step by step.** With the order reversed:

```
1. attacker requests victim's version id  → cache miss → DB authz fails → 404 ✓
2. victim  requests their own profile     → authorized → profile cached
3. attacker requests the same id again    → cache HIT before authz → 200 ✗
```

Note step 2: the leak requires a *legitimate* request to warm the cache first,
which is exactly why it never reproduces in a cold-start test.

**Interview answer.** "Authorization runs before the cache on every request,
including hits. If it ran after, the first request would 404 correctly and every
subsequent one would serve another user's data from Redis — an IDOR that only
appears once real traffic has warmed the cache. The check is exposed as a public
`authorize()` on the service rather than the route reaching into a private
method, because hiding a security-relevant call behind an underscore is how it
gets skipped later."

**On the latency of authorizing every request** (Sri's question, this session).
The current cost is three round-trips (version → dataset → project), all indexed
PK lookups — the expense is round-trips, not query work. In priority order:

1. **Collapse the three reads into one JOIN** filtered by `owner_id`. Same
   answer, one round-trip. Pure win, no trade-off; do this first.
2. **Denormalise `owner_id` onto `dataset_versions`**, with a composite FK to
   `projects (id, owner_id)` — the composite unique index migration 0002 added
   for exactly this purpose. The constraint makes a denormalised owner that
   disagrees with its project *unrepresentable*, which is what separates safe
   denormalisation from a second source of truth.
3. **Never cache the authorization decision.** That directly contradicts week 2's
   decision to load identity from the database on every request, and reintroduces
   the staleness window that decision closed — a deactivated user would keep
   access for the TTL. The profile is cacheable *because it is immutable*; an
   authorization decision is the opposite.

**Common mistakes.**
- "Just include the user id in the cache key." It does not help: a revoked user
  still hits their own warm entry, and it multiplies memory by the number of
  users without removing a single database read on a miss.
- Testing cache behaviour only from a cold start, which passes on the broken
  ordering.

**Related questions.** Why 404 and not 403 (phase 2, §2)? Why is the *findings*
endpoint deliberately uncached?

---

## 3. Idempotency under at-least-once delivery

**Concept.** A queue that guarantees at-least-once delivery guarantees duplicates.
The application check is an optimisation; the database constraint is the
guarantee.

**Where it appears.** Migration 0004's `dataset_profiles_version_uniq` (UNIQUE on
`dataset_version_id`), and `application/profiling.py::profile_version`, whose
`if existing is not None: return` is a fast path — not the safety mechanism.
`tests/integration/test_profiling_flow.py::test_a_second_profile_for_one_version_is_refused_by_the_database`
asserts the constraint directly with a raw INSERT, bypassing the service.

**What happens in a genuine race.**

```
Worker A                          Worker B
get_profile() → None              get_profile() → None      ← both read before either writes
parse 100 MB                      parse 100 MB
INSERT profile, findings
UPDATE dataset_versions shape
COMMIT ✓
                                  INSERT profile → UNIQUE violation
                                  COMMIT → IntegrityError
                                  ROLLBACK: profile, findings AND
                                            the shape update all discarded
```

**Interview answer.** "The read-then-insert is a TOCTOU race and we don't pretend
otherwise. The unique constraint on `dataset_version_id` is what actually
arbitrates: the loser's commit raises, the unit of work maps it to a
`ConflictError`, and because all three writes are one transaction the rollback
leaves nothing partial. The early-return check exists purely to skip a 100 MB
pandas parse on a sequential duplicate — it prevents cost, not corruption."

**The part that is easy to miss.** The losing worker must treat that
`ConflictError` as **success and ack the job**, not as a failure to retry. A
duplicate delivery that fails the job goes back on the queue forever. That is
what the `was_cached` flag on `ProfiledVersion` is for.

**Why this is safe at all.** Because the input is immutable. A dataset version's
bytes can never change, so a profile computed twice is the same profile.
Idempotency here is a property of the data model, not of clever code.

**Common mistakes.**
- `if not exists: insert` in application code as the guarantee. It is a race under
  any concurrency.
- Retrying the job after a uniqueness conflict.
- Writing results and marking the job done in two transactions — a crash between
  them loses the completion. Keeping the queue in Postgres is what makes one
  transaction possible (`hld.md` §4.2).

**Related questions.** Why does the *upload* path deliberately not lock the
dataset row when computing the next version number (phase 3, §5)? Same shape,
same answer.

---

## 4. `def` vs `async def`, the threadpool, and the GIL

*(Spaced repetition from phase 1. This is where the week-4 answer was wrong.)*

**Concept.** FastAPI routes a handler by whether it is declared `def` or
`async def`, and the rule is the reverse of the intuitive one.

```
def       endpoint  →  runs in the threadpool   (event loop stays free)
async def endpoint  →  runs ON the event loop   (must never block)
```

**The inversion to unlearn.** The week-4 answer said "`/healthz` is `async def`,
so FastAPI places it in the ThreadPoolExecutor." Both halves are wrong: it is
`def` (`api/routes/health.py:41`), and `async def` is precisely what would *not*
go to the threadpool. The conclusion — that it lands in the threadpool — was
right by accident. `readyz` is `def` for the reason stated in the code: it makes a
blocking driver call, and a blocking call inside `async def` freezes the event
loop for every concurrent request, which is far worse than occupying one thread.

**Where the limits actually bind.** Threadpool defaults to 40 threads; the DB pool
is `db_pool_size=5 + db_max_overflow=5 = 10` (`config.py:41-42`).

```
  4 concurrent parses →  CPU saturation      (4 of 40 threads, 4 of 10 conns — pools fine)
 10 concurrent        →  DB pool exhausted   (11th waits db_pool_timeout_seconds=5, then 503)
 40 concurrent        →  threadpool exhausted — only now does /healthz queue
```

At four uploads a fifth user's `/healthz` gets a thread immediately. It is
**CPU-starved, not blocked** — slower, likely still inside a probe timeout on a
multi-core box. The "liveness probe times out and the orchestrator kills the
container" failure is real but arrives at ~40 concurrent parses, not 4.

**The GIL — the part that inverts.** Pandas and NumPy **release the GIL** inside
their C routines. That is what allows four threads to genuinely saturate four
cores. If they *held* the GIL, the four parses would serialise onto one core:
worse wall-clock per upload, but three cores left free and the box still
responsive.

So: "The GIL releasing is what makes this dangerous. A pure-Python parse would be
slow but leave the machine responsive; pandas releasing the GIL lets four uploads
consume the whole box."

**Interview answer.** "Profiling is minutes of CPU, so it is not allowed in a
request — it is the body of a worker job. If someone did wire it into the upload
endpoint, each upload would occupy one of ~40 threadpool threads and one of 10
pool connections, but CPU would saturate long before either pool did, because
pandas releases the GIL and genuinely uses every core. ADR-011's revisit trigger
is specifically *measured* threadpool saturation, and we haven't measured it."

**Common mistakes.**
- Inverting the `def` / `async def` routing rule.
- Assuming the GIL serialises numeric work. It does not, for pandas/NumPy.
- Naming the threadpool as the first limit when the DB pool is 4× smaller and CPU
  is smaller still.
- Putting a blocking call in an `async def` handler — the single worst version of
  this mistake, because it stalls every concurrent request rather than one.

**Related questions.** Why is `/healthz` deliberately not checking Postgres
(phase 1, §2)? Why did a missing `connect_timeout` turn a database outage into
thread exhaustion (phase 1, §1)?

---

## 5. Why revocation must be committed on the failure path

*(Spaced repetition from phase 2.)*

**Concept.** The normal rule — an exception rolls the transaction back — is wrong
when the work being undone is a security control and the exception is the alarm.

**Where it appears.** `domain/repositories.py::UnitOfWork` exists for this single
requirement; `application/auth.py` commits the family revocation and *then*
raises.

**Interview answer.** "On refresh-token reuse we revoke the whole family and fail
the request. If we let the exception roll back, the revocation would be undone by
the same exception that detected the compromise — the attacker trips the alarm
and cancels it in one motion. So the unit of work commits the revocation
explicitly before the error propagates."

**The part the week-4 answer stopped short of.** It is not that one revocation is
lost. **The detector can never fire, permanently.** Every subsequent reuse
re-detects, re-revokes, re-raises and re-rolls-back, forever. The system ends up
in the worst available state: it knows it is compromised and discards the evidence
on every single detection.

And the legitimate user is the one who pays. Their session keeps working, they are
never forced to re-authenticate, and they get no signal at all. A working
revocation logs them out and forces a password the attacker does not have —
turning a stolen refresh token into a dead end. That conversion is the entire
value of reuse detection.

**Common mistakes.**
- "The exception handler will roll back, which is safer." It is the opposite here.
- Treating reuse detection as logging. If the revocation is not durable, the
  detection is decoration.
- Forgetting that the *user-visible* consequence of a working revocation — being
  logged out — is the security outcome, not a side effect.

**Related questions.** Why are refresh tokens opaque rather than JWTs? Why SHA-256
rather than argon2 for hashing them?

---

## Session scorecard

| # | Topic | Result |
|---|---|---|
| 1 | Byte-scan column cap, direction of inaccuracy | correct and complete |
| 2 | Authorization before cache | correct and complete; good follow-up question on latency |
| 3 | Idempotency under at-least-once | correct; missing only "ack, don't retry, on conflict" |
| 4 | `def`/`async def`, threadpool, GIL | **conclusion right, rule inverted; numbers overstated; GIL reasoning backwards** |
| 5 | Committed revocation | core correct; missing the "alarm can never fire" escalation |

Weakest area remains distributed-systems and runtime failure modes — specifically
the FastAPI concurrency model and the GIL. §4 above is the one to re-read cold.
