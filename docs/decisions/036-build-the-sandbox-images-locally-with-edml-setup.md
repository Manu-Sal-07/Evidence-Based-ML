# ADR-036: Build the sandbox images locally with `edml setup`; publish nothing

**Status:** Accepted · 2026-12-20 · Sri chose this over publishing to GHCR, and over offering both.

## Context

`edml` installs from the repository in 16 s and runs outside it (verified in a fresh venv), but
`--docker` needs the two sandbox images, which could only be built from a clone, by
`docker build -f deploy/trace.Dockerfile ...`. A new user had no supported way to get them.

## Decision

- **The wheel carries the build files.** Hatch's `force-include` copies `deploy/trace.Dockerfile`,
  both pin files and `install-pinned` into `app/audit/_image/` at build time, so `deploy/` stays
  the single source.
- **`edml setup` builds the images from the installed package.** `app/audit/images.py` lays out a
  temporary build context shaped like the repository root: the `deploy/` files, plus the
  installed `app` package as `src/app`. It then runs the repository's own two `docker build`
  commands. A user builds exactly the code they installed. In a checkout, the same files are
  read from `deploy/` and `src/`.
- **`--wheels DIR`** copies vendored Linux wheels into the context. This is for machines whose
  containers cannot reach PyPI, as on the development machine (measured 2026-12-09).
- **`--no-legacy`** skips the 2021–23 era image (ADR-027).

**Rejected for now:**
- Publishing to GHCR. Pulling is faster, but it publishes images publicly and ties every release
  to a push.
- Offering both, which is the most to maintain.

## Consequences

- **Verified end to end, 2026-12-20.** In a fresh venv outside the repository, with both images
  untagged, `edml setup --wheels deploy/wheels` built both images, and an audit then ran in them:
  INFLATED, 0.916 → 0.679.
- **The first build takes minutes.** It downloads about 150 MB of pinned wheels, which is the
  cost of publishing nothing.
- **A failed build is reported and stops setup.** It is never half-applied: an image is only
  retagged when its build succeeds. Docker Desktop dropped the build connection once in the
  verification run, and a plain retry succeeded.
