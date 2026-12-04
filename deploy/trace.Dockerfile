# The audit trace image (ADR-017): runs ONE user notebook or script under the
# trace hooks. For code you did not write (`edml audit --docker`).
#
#   docker build -f deploy/trace.Dockerfile -t evidence-driven-ml-trace:dev .
#
# Same posture as the sandbox image (ADR-005) and the same flags at run time
# (--network=none, read-only rootfs, non-root, --cap-drop=ALL, limits), but a
# DIFFERENT image on purpose: it carries the notebook machinery (ipykernel,
# nbclient) and the libraries user notebooks import, none of which belong in the
# server's minimal training image. Versions are pinned to what the local runner
# is tested against, because "same notebook, same image, same numbers" is the
# reproducibility claim the audit rests on.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
      "pandas==2.3.3" \
      "numpy==2.0.2" \
      "scikit-learn==1.9.1" \
      "imbalanced-learn==0.14.2" \
      "pydantic==2.13.5" \
      "nbclient==0.11.0" \
      "nbformat==5.11.1" \
      "ipykernel==7.4.0" \
      "psutil==7.2.2"

# Only the trace package. The rest of `app/` (api, application, infrastructure,
# agents, worker, security) is not copied, so it cannot be imported.
WORKDIR /app
COPY src/app/__init__.py            /app/app/__init__.py
COPY src/app/audit/__init__.py      /app/app/audit/__init__.py
COPY src/app/audit/trace            /app/app/audit/trace
# The analysis worker and the replay it runs (they unpickle, so they live here).
COPY src/app/audit/analysis         /app/app/audit/analysis
COPY src/app/audit/reconstruct      /app/app/audit/reconstruct
# reconstruct.plan reuses the pure lineage helpers from inspect.
COPY src/app/audit/inspect          /app/app/audit/inspect
# data_checks measures feature/target association with the platform's pure helper.
COPY src/app/ml/__init__.py         /app/app/ml/__init__.py
COPY src/app/ml/association.py      /app/app/ml/association.py

# The rootfs is read-only at run time; the kernel, matplotlib and Jupyter need
# somewhere writable, and /tmp is a tmpfs.
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    JUPYTER_RUNTIME_DIR=/tmp/jupyter-runtime \
    JUPYTER_DATA_DIR=/tmp/jupyter-data \
    IPYTHONDIR=/tmp/ipython \
    MPLCONFIGDIR=/tmp/mpl \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# Fail the build, not the audit, if the entry point cannot import.
RUN python -c "import app.audit.trace.container_entry, app.audit.trace.hooks, app.audit.analysis.worker, app.audit.analysis.data_checks, app.audit.analysis.interventions, app.audit.analysis.describe"

USER 65534:65534
WORKDIR /input
ENTRYPOINT ["python", "-m", "app.audit.trace.container_entry"]
