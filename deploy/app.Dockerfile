# The application image — both of ADR-001's processes, `api` and `worker`.
#
# One image, two entrypoints. `docker-compose.prod.yml` runs this same image
# once as `api` (`uvicorn app.api.main:create_app --factory`) and once as
# `worker` (`python -m app.worker`), because the two processes share their
# entire dependency surface and their entire `src/app` tree — only the
# command differs, and duplicating the whole install layer into a second
# image would buy no isolation. The isolation boundary that actually matters
# is `deploy/sandbox.Dockerfile`, which is minimal *as a security control*;
# this image is not, because both processes genuinely need the full stack —
# SQLAlchemy, boto3, redis, FastAPI, LangGraph — and the worker additionally
# needs the Docker SDK to launch sandbox containers at all.
#
#   docker build -f deploy/app.Dockerfile -t evidence-driven-ml-app:dev .
#
# **On the worker's access to the Docker socket.** `docker-compose.prod.yml`
# mounts the host's `/var/run/docker.sock` into the `worker` service so it can
# launch sandbox containers (ADR-005). `threat-model.md` §95 already records
# that socket as root-equivalent access to the host, with its own closing
# condition (a socket proxy, deferred past V1) — running the worker process
# itself as a non-root user inside its own container would not meaningfully
# contain that, since reaching the socket at all is the privilege boundary,
# not what uid asks it for a container. So this image sets no `USER` and
# defaults to root; `api`, which never touches the socket, is pinned to a
# non-root user in compose instead, where the two services can differ.

FROM python:3.12-slim AS builder

# Pinned, matching the discipline `sandbox.Dockerfile` already states out
# loud: a floating build tool is one more thing that can silently change what
# "the same repo" produces.
RUN pip install --no-cache-dir uv==0.9.28

WORKDIR /app

# Dependencies first, in their own layer, before any application code is
# copied in — editing a `.py` file must never invalidate the (slow) dependency
# install. `--no-install-project` on this pass installs only what `uv.lock`
# pins, not this package itself, which does not exist as installable code yet
# at this point in the build.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Now the source, and a second sync that installs the project itself in
# editable-less, non-dev mode. `--frozen` both times: a build that silently
# re-resolved against a newer `uv.lock` than the one committed would be
# exactly the "same repo, different numbers" failure ADR-005's pinned sandbox
# image exists to prevent, one layer up.
COPY src ./src
COPY alembic.ini ./
# hatchling reads `readme = "CONTEXT.md"` (pyproject.toml) while validating
# the project's own metadata during this second sync — the first sync never
# needed it because `--no-install-project` skips building this package at all.
COPY CONTEXT.md ./
RUN uv sync --frozen --no-dev

FROM python:3.12-slim

WORKDIR /app
COPY --from=builder /app/.venv ./.venv
# `src` carries the migrations too — `alembic.ini`'s `script_location` is
# `%(here)s/src/app/infrastructure/db/migrations`, so copying the whole tree
# once is what keeps this image and a local `uv run alembic upgrade head`
# resolving the exact same path, rather than two copies of the same files
# that could drift.
COPY --from=builder /app/src ./src
COPY --from=builder /app/alembic.ini ./alembic.ini

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Verify at build time that both entrypoints import cleanly with exactly the
# dependencies this image installed — the same "catch it at build, not at
# first run" discipline `sandbox.Dockerfile` uses.
RUN python -c "import app.api.main, app.worker.__main__"

EXPOSE 8000

# No default CMD. `docker-compose.prod.yml` supplies the command per service
# — this image is the shared artifact, not an opinion about which process it
# is being asked to run.
