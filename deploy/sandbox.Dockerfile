# The sandbox image (ADR-005).
#
# One container per experiment, running `app.sandbox.runner` against two files
# on a read-only mount. It is started with --network=none, --cap-drop=ALL, a
# read-only rootfs, a non-root user, and memory/cpu/pids limits; see
# `app/sandbox/docker.py` for the flags and `app/sandbox/limits.py` for the
# numbers.
#
#   docker build -f deploy/sandbox.Dockerfile -t evidence-driven-ml-sandbox:dev .
#
# **The dependency list below is a security control, not a size optimisation.**
# It installs what the runner needs and nothing else. There is no SQLAlchemy,
# no psycopg, no boto3, no redis, no FastAPI and no Docker SDK in this image —
# so a compromised container has no database driver to connect with, no S3
# client to exfiltrate through, and no Docker socket library to escalate with,
# even if it somehow acquired credentials and a network.
#
# It is also self-enforcing. `app/sandbox/runner.py` is contractually forbidden
# from importing infrastructure, and if someone adds such an import anyway the
# image fails to start with an ImportError rather than quietly gaining a
# capability. The image *is* the test for that rule.

FROM python:3.12-slim

# Pinned, not floating. "Same spec + same dataset bytes + same image = same
# numbers" is the reproducibility claim the whole evidence model rests on, and
# a floating dependency silently breaks it: a scikit-learn point release that
# changes a default would move a stored metric with nothing in the plan or the
# data to explain it.
RUN pip install --no-cache-dir \
      "pandas==2.3.3" \
      "numpy==2.0.2" \
      "scikit-learn==1.9.1" \
      "pydantic==2.13.5"

# Only the packages the runner actually imports. `api/`, `application/`,
# `infrastructure/`, `agents/`, `security/` and `worker/` are deliberately not
# copied — code that is not present cannot be imported, which is a stronger
# guarantee than a lint rule.
WORKDIR /app
COPY src/app/__init__.py            /app/app/__init__.py
COPY src/app/domain                 /app/app/domain
COPY src/app/ml                     /app/app/ml
COPY src/app/sandbox                /app/app/sandbox

ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Belt and braces with `n_jobs=1` in `ml/training.py`. These libraries read
    # the *host's* core count rather than the cgroup's, so without them a fit
    # can spawn far more threads than `--cpus` allows and fight the scheduler
    # for the whole run.
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# Verify at build time that the runner imports cleanly with only these
# dependencies present. Catches a forbidden import when the image is built
# rather than when an experiment is run.
RUN python -c "import app.sandbox.runner" && \
    python -c "import app.ml.training, app.ml.profiling"

# `nobody`. The rootfs is read-only anyway, but uid 0 inside a container is
# uid 0 to the kernel for anything that escapes a namespace, and the launcher
# passes --user as well so this is defence in depth rather than the only line.
USER 65534:65534

# No arguments, ever. The runner reads its paths from `protocol.py` constants
# shared with the launcher, so there is no argv for a caller to influence.
ENTRYPOINT ["python", "-m", "app.sandbox.runner"]
