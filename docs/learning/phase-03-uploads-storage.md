# Phase 1 (week 3) — Uploads, object storage, rate limiting: learning notes

Interview-style Q&A from the datasets/upload session. Format per `Claude.md` §11:
Concept → Where it appears → Interview answer → Common mistakes → Related questions.

---

## 1. Why hashing and uploading must be one pass, not two

**Where it appears:** `src/app/infrastructure/storage/object_store.py`,
`_HashingLimitedReader` — boto3 pulls chunks through it, and each chunk is hashed,
counted and size-checked on the way past.

**Interview answer (say this out loud):**
The obvious framing is performance — two passes double the I/O — but the real
argument is correctness, and it has two parts. First, a genuinely streaming source
is *unseekable*: an HTTP request body cannot be rewound and read a second time, so
a two-pass design doesn't merely cost more, it is impossible without first
buffering the whole thing somewhere, which is the memory-exhaustion problem we were
avoiding in the first place. Second, even with a seekable file there is a
time-of-check-to-time-of-use window between finishing the hash and starting the
upload: anything that mutates the source in that gap produces a checksum that
describes bytes other than the ones now in storage. That is worse than no checksum,
because the record claims a provenance guarantee it does not have — and provenance
is the entire point of storing the digest (ADR-007).

**Common mistakes:**
- Arguing only from I/O cost. The interviewer's follow-up is "so if disks were
  free, would two passes be fine?" — and the answer has to be no.
- Missing that our specific stream (Starlette's spooled temp file) *is* seekable and
  private, so the mutation window here is narrow; the unseekable case is what makes
  single-pass the only design that generalises.

**Related questions:** Where else in this system does a checksum get compared
against bytes, and what would a mismatch there mean? If the upload succeeds but the
connection drops before the response is sent, what does the client's retry do to the
checksum?

**Session record:**
- *Question asked:* "Beyond 'it's faster' — what specific correctness problem does the two-pass version have that the single-pass one doesn't? Name the window."
- *Answer given:* "Stream non-rewindability and TOCTOU file mutation. Unseekable streams (like HTTP request sockets) cannot be rewound or re-read. For files on disk, if the source file is modified or appended between pass 1 (hashing) and pass 2 (uploading), the hash won't match the uploaded object payload. Window: the time delay between pass 1 finishing its hash calculation and pass 2 reading the file for upload."
- *Grade:* Pass, and it names both halves — unseekability and the TOCTOU window — which is the complete answer. Worth adding only that in *our* implementation the stream is a private, seekable spool file, so the mutation half is narrow here; the unseekable case is what makes single-pass the design that generalises.

---

## 2. Why object storage is written before the database row

**Where it appears:** `src/app/application/datasets.py`, `upload()` — `put_stream`
runs, then `add` + `add_version` + `commit`.

**Interview answer (say this out loud):**
There is no transaction spanning S3 and Postgres, so the two *will* disagree
eventually and the only question is which direction of disagreement you can live
with. Storage first means a crash between the two leaves an object with no row
pointing at it: nothing references it, no user can see it, and a reconciliation
sweep can find and delete it later — ADR-007 says the row is the source of truth
precisely so that orphaned bytes are a known, recoverable state. The reverse order
means a crash leaves a row whose `storage_uri` points at nothing: the API happily
returns the dataset, and every attempt to actually read it 404s. That is a dangling
pointer, and no sweeper can fix it, because the bytes it needs never existed. The
general rule: when two stores can't be committed atomically, order them so the
failure mode is a garbage-collectable orphan rather than a broken reference.

**Common mistakes:**
- Treating it as a tidiness question ("we'd have junk in S3") rather than a
  recoverability one. The orphan is *cheap*; the dangling pointer is *corruption*.
- Forgetting to say why a sweeper can fix one and not the other.

**Related questions:** What would it take to close the window entirely — and why is
a transactional outbox (the same pattern ADR-004 cites for the job queue) the usual
answer? What does the reconciliation job need to know to distinguish an orphan from
an upload that is still in flight?

**Session record:**
- *Question asked:* "Walk me through both failure timelines: the process dies after the upload but before the commit, and the reverse. Why is only one of them recoverable?"
- *Answer given:* "Timeline 1 (S3 first, DB commit fails/process dies): an unreferenced object remains in MinIO. Recoverable — a harmless orphan that an async garbage collector scanning unlinked keys can safely delete. Timeline 2 (DB commit first, upload fails): a DB row exists pointing to a missing S3 key. Unrecoverable without manual intervention — clients get valid metadata but downloads crash with a dangling-pointer error."
- *Grade:* Pass, fully correct on both timelines and on why only one is sweepable. No correction needed.

---

## 3. Why the rate limiter's counter and TTL live in a Lua script

**Where it appears:** `src/app/infrastructure/redis/rate_limiter.py`,
`_FIXED_WINDOW_SCRIPT`.

**Interview answer (say this out loud):**
`INCR` then `EXPIRE` is two round-trips, and the gap between them is a real failure
window. Request 1 issues `INCR`, the key is created with value 1 and **no TTL**, and
then the client process dies or the connection drops before `EXPIRE` is sent. Redis
is perfectly healthy; it simply never received the second command. The key now sits
there with `TTL = -1`, and every subsequent request increments it further. Once the
count passes the limit it stays past it forever, so that caller is locked out
permanently until someone manually deletes the key — a self-inflicted denial of
service that only shows up after a crash, which is exactly when nobody is looking
for it. A Lua script fixes it because Redis executes a script to completion without
interleaving anything else, so the increment and the expiry are one indivisible
operation.

**Common mistakes:**
- Saying "Redis crashed" — it usually didn't. The client died, or the connection
  dropped, *after* Redis had already applied the `INCR`.
- Not having an answer for "why not `MULTI`/`EXEC`?" That is also atomic, but it
  cannot branch: the script only sets the TTL when the counter comes back as 1, and
  conditional logic on a value read *within* the transaction is precisely what
  `MULTI`/`EXEC` can't express. Without that condition, every request would push the
  expiry outwards and the window would never close.

**Related questions:** With a fixed window, what is the maximum number of requests a
caller can actually make in any 60-second period, and why isn't it the configured
limit?

**Session record:**
- *Question asked:* "Give me the interleaving of two concurrent requests under a plain INCR + EXPIRE implementation that produces a counter which never expires — and say what the user experiences afterwards."
- *Answer given:* "Request 1 executes INCR (key created with count=1, TTL not set yet). Process crash, network drop, or Redis disconnect occurs immediately after INCR but before EXPIRE. The key remains in Redis permanently with no expiration (TTL = -1). Subsequent requests continue incrementing, keeping the count permanently above the threshold. The user is locked out forever until a developer deletes the key or sets a TTL."
- *Grade:* Pass, precise — including `TTL = -1` and the permanent lockout. The one thing to have ready for the follow-up: why a Lua script rather than `MULTI`/`EXEC`, which is that only the script can make the `EXPIRE` conditional on the counter's value.

---

## 4. Why `ensure_bucket()` must not be able to stop the process from starting

**Where it appears:** `src/app/api/main.py`, the lifespan handler — the call is
wrapped in `try/except ServiceUnavailableError` **and**, since this session, gated on
`environment == "local"`.

**Interview answer (say this out loud):**
An unhandled exception in startup means the process exits, the orchestrator restarts
it, it exits again — CrashLoopBackOff, with exponential backoff that outlives the
original outage. The same reasoning as the week-1 liveness-probe decision: a
dependency being unavailable must degrade the service, never prevent it from
existing. But there is a second, sharper argument specific to buckets. In production
the bucket is provisioned by infrastructure-as-code, and the application's
credentials quite reasonably do not include `s3:CreateBucket` — least privilege says
an app that only reads and writes objects should not be able to create or delete
containers. So an app calling `create_bucket` at boot is doing infrastructure's job
with permissions it shouldn't have, and failing at it is the *expected* outcome, not
an error worth crashing over. That is why the call is now local-dev only: it exists
purely so a fresh `docker compose up` works without a manual `mc mb`.

**Common mistakes:**
- Framing it purely as "don't crash on startup" and missing that the operation
  itself is misplaced in production — the fix is not just catching the error, it is
  not attempting the write at all.

**Related questions:** If the bucket genuinely does not exist in production, where
should that be detected — and should `/readyz` check object storage the way it
checks Postgres?

**Session record:**
- *Question asked:* "What would have broken if I'd let that exception propagate — and is your answer different for MinIO than it would be for Postgres?"
- *Answer given:* "If the exception propagates the application crashes on boot (CrashLoopBackOff), preventing deployment. MinIO: in production, buckets are typically pre-provisioned via IaC with strict IAM policies. Application credentials often lack s3:CreateBucket permissions — if ensure_bucket() crashes the app when CreateBucket fails, deployment fails even though the bucket already exists and is fully functional. Postgres: DB migrations must be applied, but runtime connection failure handling at startup still should not crash liveness probes."
- *Grade:* Pass, and the IAM point is better than the reason that was in the code comment — good enough that it changed the code. `ensure_bucket()` is now gated on `environment == "local"`, and the test harness provisions the bucket itself, which makes the test setup mirror how production actually gets one. One correction on the Postgres half: the *policy* is not different for the two — both follow "never make a dependency a hard startup requirement." What differs is that creating a bucket is a one-time provisioning action that belongs to IaC, whereas a database connection is a per-request concern; that is a difference in the nature of the operation, not in the startup rule.

---

## 5. Concurrent version numbers, and a question built on a false premise

**Where it appears:** `src/app/application/datasets.py`, `upload_version()`;
`src/app/infrastructure/db/repositories.py`, `SqlAlchemyUnitOfWork.commit()`;
migration `da9f8b7800d3`, the `(dataset_id, version)` unique constraint.

**Interview answer (say this out loud):**
`next_version_number()` reads `MAX(version)` without taking a lock, and that is
deliberate: locking the dataset row for the full duration of a 100 MB upload would
serialise every upload to that dataset behind the slowest one. So two concurrent
requests genuinely can both read the same answer. The unique index on
`(dataset_id, version)` is what actually decides — one `INSERT` commits, the other
violates the constraint and Postgres raises `23505`. That surfaces as SQLAlchemy's
`IntegrityError` at the moment of commit, which the unit of work translates into a
domain `ConflictError` (checking the constraint name so the message is specific to a
version race rather than generic), and the API edge maps to **409**. The general
shape is the same one used for duplicate email registration: never check-then-insert,
because the check is stale the instant it returns — let the database arbitrate and
handle the violation.

**Common mistakes:**
- Inventing an exception class name. There is no `VersionConflictError` in this
  codebase, just as there is no `TokenReuseError` — both are `ConflictError` and
  `AuthenticationError` respectively. Naming the *actual* type matters in an
  interview, because it is checkable.
- Assuming a lock is the obvious fix. It is available, and the reason it is rejected
  here is throughput under long uploads — worth saying out loud rather than leaving
  the constraint looking like the only option.

**Related questions:** If the loser gets a 409, should the client retry
automatically — and what makes that safe or unsafe given the object has already been
written to storage under a key containing the losing version number?

**Session record:**
- *Question asked:* "Two requests upload to the same dataset at the same instant; both call `next_version_number()` and both get back 2. Trace what each does from there, and say which specific error the loser gets and where it surfaces."
- *Answer given:* "Both call next_version_number(D1), query MAX(version), both receive 1, both calculate new_version = 2. Request A inserts (D1, 2) and commits successfully. Request B attempts to insert (D1, 2), which raises a DB IntegrityError (UniqueViolation, Postgres 23505). The repo catches this and raises a VersionConflictError, which the API edge surfaces as HTTP 409."
- *Grade:* The reasoning is correct end to end — the race, `23505`, `IntegrityError`, and 409 are all right. Two corrections. The small one: the type is `ConflictError`, not `VersionConflictError`, and it is raised by `SqlAlchemyUnitOfWork.commit()` rather than by the repository — a repeat of the invented-class-name habit from week 2's `TokenReuseError`.
  The large one is mine, not his: **the question was built on a false premise.** At the time it was asked, `next_version_number()` was never called by anything. `upload()` hard-coded `version_number = 1` and minted a fresh `dataset_id` every time, so no two uploads could ever collide and the race described was impossible. The port method and its implementation were dead code, and "versions" — an explicit week-3 deliverable — was unbuilt scaffolding. Grading the answer surfaced that, and it was fixed in the same session: `POST /api/v1/datasets/{dataset_id}/versions` now exists, calls `next_version_number()`, and the collision path is covered by `test_racing_uploads_for_the_same_version_lose_on_the_unique_index`. The answer above describes the code as it now is.
