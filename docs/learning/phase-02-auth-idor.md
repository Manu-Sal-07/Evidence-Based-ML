# Phase 1 (week 2) — Auth, IDOR: learning notes

Interview-style Q&A from the auth/authorization session (refresh rotation, IDOR
defence, identity-per-request, fail-closed config, Redis degradation). Format per
`Claude.md` §11: Concept → Where it appears → Interview answer → Common mistakes →
Related questions.

---

## 1. Reuse detection: why the revocation must be committed before the error is raised

**Where it appears:** `src/app/application/auth.py`, `AuthService.refresh` — the
reuse branch calls `self._refresh_tokens.revoke_family(...)` then
`self._uow.commit()` *before* `raise AuthenticationError(...)`.
`src/app/api/dependencies/auth.py`, `get_session` — every request's session is
unconditionally rolled back and closed in a `finally` block once the request ends.

**Interview answer (say this out loud):**
The revocation and the failure are two separate effects, and only one of them
happens automatically. `AuthenticationError` propagating out of the service is
enough on its own to make this one request return 401 — that happens regardless of
whether anything was committed. What commit buys is persistence of the *side
effect*: without it, `revoke_family`'s `UPDATE` executes inside the session but is
never durable. The API edge's exception handler doesn't touch the database at
all — it only formats a response and logs. The actual rollback, if commit were
skipped, happens in `get_session`'s `finally` block, which unconditionally rolls
back and closes the session at the end of every request, success or failure. So a
version without the explicit commit would still correctly reject the replayed
token — but the family would never actually become revoked in the database. The
victim's already-rotated, still-valid token, and every other token in that family,
would stay fully usable. The alarm fires, but the lock never engages.

**Common mistakes:**
- Assuming the exception handler is what undoes uncommitted writes. It never
  touches the session; the rollback is a property of the request-scoped session
  dependency's teardown, not of error handling.
- Missing that raising the error and persisting the revocation are independent —
  it's possible to get the 401 right on this one request while completely failing
  to protect any future request in the same family.

**Related questions:** If `revoke_family` and `commit()` were reordered so commit
happened *first* and the family-revocation `UPDATE` came after, could a crash
between them leave the system in a state where the error was never seen by the
caller but the family was revoked anyway — and would that be a real problem?

**Session record:**
- *Question asked:* "An attacker steals a refresh cookie. Walk me through what happens on the attacker's first refresh, and then on the victim's next one. Then: in `application/auth.py`, why is `self._uow.commit()` called on the reuse path *before* raising — and what specifically breaks if we drop that line and let the API edge roll back on the exception instead?"
- *Answer given:* "attackers 1st refresh: attacker uses stolen refresh token, auth service issues new access/refresh token pair and marks the old refresh token as invalid. victims next refresh: victim attempts to use the same (attacker used) refresh token. auth service detects token reuse, identifying a security compromise. Why self._uow.commit() is called before raising: to handle token reuse, the service revokes entire token family in the db, if commit() is not called before raising the TokenReuseError exception API edge's exception handler rolls back the db transaction."
- *Grade:* Mostly correct — the reuse mechanism and the reason a commit matters are both right. Two corrections: there is no `TokenReuseError` class in this codebase (both reuse and every other auth failure raise the same `AuthenticationError`, deliberately, so no failure mode is distinguishable from another); and the rollback that would undo an uncommitted revocation is performed by `get_session`'s `finally` block, not by the API edge's exception handler, which never touches the database. Full trace above.

---

## 2. 404 vs 403 for IDOR, and what can still leak existence

**Where it appears:** `src/app/application/projects.py`, `get_owned_project` —
raises `NotFoundError` (→ 404) whether the project is missing or belongs to someone
else, never `AuthorizationError` (→ 403).
`tests/security/test_idor.py`,
`test_a_foreign_project_is_indistinguishable_from_a_missing_one` — asserts status,
error code *and* message are byte-identical for both cases.

**Interview answer (say this out loud):**
403 on a resource that isn't yours confirms the row exists — you've turned an
authorization check into an existence oracle, and an attacker can walk every UUID
in a namespace and learn which ones are real. 404 collapses "not yours" and
"doesn't exist" into one observable outcome, so both cases have to be constructed
identically: same status, same error code, same message, and — worth naming
explicitly — the code path that produces them has to actually be the same code
path, not two branches that happen to return the same string today. In this repo
that's `get_owned_project`'s single `if project is None or project.owner_id !=
user.id: raise NotFoundError(...)` — one line, one outcome, not two checks that
could drift apart.

**Common mistakes:**
- Stopping at "403 leaks existence" without naming a residual channel once 404 is
  used everywhere — the interesting part of this question is what's *still* true
  after the obvious fix.
- Claiming a specific measured leak (a timing gap, an exact number) without having
  measured it. That's the actual mistake in this answer, and it's worth catching
  precisely because this project's own rule (`Claude.md` §4.5) exists to prevent it.

**Related questions:** Would rate limiting (week 3) introduce a *new* oracle if it
returned a different status for "you're rate limited on your own resources" vs
"you're rate limited on someone else's"? What would the actual measurement to test
for a timing side channel here look like, and how many samples would you need
before a difference was meaningful rather than noise?

**Session record:**
- *Question asked:* "A reviewer pushes back: '404 is dishonest — the project *does* exist, and 403 is the semantically correct code.' Defend the choice. Then, assuming 404 everywhere: name something that could still leak whether that project exists."
- *Answer given:* "403 confirms existence, leaking IDs; 404 hides it, preventing enumeration. What can still leak: DB timing side-channels — fetching a real project performs a lookup + permission check (~10ms) while a nonexistent one returns on an index miss (~1ms); an attacker can measure latency to discover valid IDs despite the 404."
- *Grade:* The core defense (403 leaks, 404 hides) is exactly right and matches `threat-model.md` §69. The residual-leak answer picked the right *category* — a timing side channel is a legitimate concern in general — but two things are off. First, it doesn't actually match this code: `get_owned_project` runs the same single indexed `SELECT` whether the row exists or not (there is no separate "permission check" query only foreign rows pay for), so the described mechanism isn't present here. Second, and more importantly: `~10ms` and `~1ms` were stated as fact with nothing measured — which is precisely the thing `Claude.md` §4.5 exists to catch, and the irony is worth sitting with. The stronger answer: "a timing channel is theoretically possible here; whether it's real needs measuring, not assuming" — an honest hypothesis beats a confident, invented number, especially on a project whose whole premise is not claiming what hasn't been measured.

---

## 3. Loading identity from the database on every request: the cost, and how to actually check it

**Where it appears:** `src/app/api/dependencies/auth.py`, `get_current_user` —
verifies the JWT, then does `SqlAlchemyUserRepository(session).get_by_id(...)`
before returning the identity. Decided explicitly this session over trusting the
token's claims (see `PROGRESS.md`, week 2).

**Interview answer (say this out loud):**
The token proves identity only; role and active-status are read fresh from
Postgres on every authenticated request, which costs one indexed primary-key
lookup and buys immediate revocation — proven directly by
`test_deleted_user_loses_access_immediately`, where a still-unexpired token stops
working the instant `is_active` flips, rather than up to fifteen minutes later. The
honest cost is exactly what the objection says: every authenticated request now
depends on Postgres being reachable. But that isn't a *new* dependency this
decision introduces — ADR-002 already makes Postgres the single system of record
for everything, and ADR-004 puts the job queue there too, so there was never a
code path in this system that survived Postgres being down. Reading the user on
every request doesn't create a new single point of failure; it just makes an
existing one apply one step earlier in the request. What would actually settle the
"how bad is the added latency" question empirically: p50/p95/p99 on an
authenticated route with and without the lookup, Postgres CPU/QPS attributable to
that one query, and error rates under simulated pool saturation or failover —
which is the same shape of benchmark `hld.md`'s own non-functional-targets table
already commits to ("Read API p95 < 200ms... measured via k6/locust against local
compose").

**Common mistakes:**
- Defending the choice only with "we measured it" language before anything has
  actually been measured — naming the plan is good; it should be labelled a plan,
  not a result.
- Missing the reframe that this isn't a new single point of failure — without it,
  the objection sounds like a real regression instead of "the same dependency,
  slightly earlier."

**Related questions:** If this lookup someday shows up as a real bottleneck under
load, what's the smallest change that keeps immediate revocation but removes the
per-request query — and what does *that* change cost?

**Session record:**
- *Question asked:* "An interviewer says: 'So your auth is stateless in name only — you've added a round-trip to every request, and now no authenticated request can be served if Postgres is degraded.' Answer that. And per our own rule about not claiming performance without measuring: what exactly would you measure to find out whether they're right?"
- *Answer given:* "Pure stateless JWTs cannot instantly revoke access for banned/deleted accounts without a revocation store; querying the user on every request converts an eventual-consistency vulnerability window into immediate enforcement. What to measure: (1) latency overhead, p50/p95/p99, with and without the DB lookup via APM/pytest-benchmark; (2) database load — Postgres CPU/QPS for that SELECT; (3) availability impact — error rates during simulated pool saturation or failover."
- *Grade:* Pass, and the measurement plan is genuinely good — specific, instrumented, and it's the right instinct on a project that penalizes unmeasured performance claims. The one thing to add for the strongest version of this answer: the "no new SPOF" reframe above, which turns the interviewer's objection from a regression into a non-issue rather than just an accepted cost.

---

## 4. Why a randomly generated `JWT_SECRET` at startup is worse than refusing to start

**Where it appears:** `src/app/config.py`, `jwt_secret: str = Field(min_length=32)`
— no default, exactly the same fail-closed shape as `database_url` (established
week 0/1 in the Alembic `env.py` discussion and `docs/learning/phase-01-api-foundation.md`).

**Interview answer (say this out loud):**
A generated-at-startup secret solves the "forgot to set one" problem by trading it
for two worse ones. Locally, every reload or restart mints a new secret, so every
previously issued access token instantly stops verifying — a developer gets logged
out by their own file-watcher. In production it's not cosmetic: `hld.md`'s
container view has the API process running as multiple horizontally-scaled
instances (ADR-001), and each one would generate its *own* random secret
independently. A token minted by instance A carries a signature only A's secret
can verify; the load balancer's next request lands on instance B, which rejects it
as an invalid signature. The failure is intermittent, load-balancer-routing
dependent, and would look like a flaky bug rather than what it actually is — a
fleet that never agreed on a shared secret in the first place. The fix that
actually works is what we did: no fallback, fail loudly at boot with an actionable
message, and a placeholder in `.env.example` that is obviously not meant to be
used as-is.

**Common mistakes:**
- Treating this as only a local-dev inconvenience and missing that it's fatal at
  the architecture level the moment there's more than one process — which for this
  system is not hypothetical, it's the stated scaling model.

**Related questions:** If secrets eventually need to rotate without downtime (a
compromised key, say), what would have to change here, given the current design
accepts exactly one active secret?

**Session record:**
- *Question asked:* "Two sessions ago you argued for fail-closed behaviour on `DATABASE_URL`. Now argue the other side. A reviewer says: 'You've broken every developer's environment over a value with an obvious safe default — just generate a random secret at startup when none is set.' What's specifically wrong with that, and what breaks the moment you run more than one API process?"
- *Answer given:* "Local dev pain: every dev server auto-reload or process restart invalidates all active tokens, forcing constant re-auth. Multi-worker breakdown: running >1 API process causes each process to generate a different random secret — a token signed by worker A is rejected as invalid by worker B, causing intermittent 401 errors. So: maintain strict JWT_SECRET validation at startup, provide a dummy default only in .env.example for local dev."
- *Grade:* Pass, fully correct — right failure in dev, right failure at scale, right fix, and it's exactly what's implemented. No correction needed.

---

## 5. Redis down: why login fails closed and reading projects fails open

**Where it appears:** `docs/security/threat-model.md` §60/§64 (not yet
implemented — week 3 builds the actual rate limiter). Decided in ADR-004's
framing, restated in `hld.md` §6's failure-modes table: "Rate limiter fails
**closed** on expensive/auth endpoints; reads **fail open** with a logged alarm."

**Interview answer (say this out loud):**
The two endpoint classes have opposite risk profiles when the thing protecting
them disappears. Login is a high-value target for credential stuffing and
brute-force — if Redis goes down and the rate limiter can't verify a caller is
within budget, letting every request through by default hands an attacker
unlimited guesses for exactly as long as the outage lasts. So it fails closed:
without Redis, the endpoint has to actively refuse rather than silently skip the
check. Listing your own projects carries none of that risk — nobody brute-forces
a read of their own data — so failing open there preserves the product's core
availability against an infrastructure component, Redis, that this system already
treats as allowed to be lossy (ADR-004: rate limiting and cache only, nothing that
must survive a restart). The asymmetry is deliberate per endpoint class, not a
global policy, and the "fail open" side is meant to be loud, not silent —
`hld.md` specifically pairs it with a logged alarm, so an ops response still gets
triggered even though users aren't blocked.

**Common mistakes:**
- Treating "fails closed" as "blocks everyone forever" instead of "refuses this
  specific request category while the dependency is down" — it's scoped to
  auth/expensive endpoints, not a global outage switch.
- Describing the read path as "fails open" without the second half — silent
  fail-open and alarmed fail-open are very different postures, and the spec
  explicitly wants the alarmed version.

**Related questions:** Week 3 will actually implement this. What does "fails
closed" look like as an HTTP response — a `503` because the limiter itself is
down, or a `429` as if the limit were hit? Does the answer change depending on
whether a client should retry immediately or back off?

**Session record:**
- *Question asked:* "ADR-004 says the rate limiter fails closed on auth endpoints but fails open on reads. Week 3 implements it. Redis dies at 2am. Walk me through what a user trying to log in sees versus a user listing their projects — and why those two answers are deliberately opposite."
- *Answer given:* "User logging in: fails closed — auth endpoints are high-risk targets for brute-force/credential-stuffing; failing open would expose the system to unthrottled attacks while Redis is down. User listing projects: fails open — read endpoints are low-risk for brute-force; failing open preserves core product availability when a non-critical infra cache dies."
- *Grade:* Pass — correct on both endpoints and correct on the reasoning for each. Missing only the "logged alarm" half of the fail-open case, which the spec pairs with it deliberately, and worth flagging that this is a design commitment being defended ahead of week 3's actual implementation.
