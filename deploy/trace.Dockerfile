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
# One Dockerfile, two images (ADR-027). The defaults build the current image; the legacy
# image -- Kaggle's 2021-2023 library era, for notebooks that call APIs since removed -- is
# the same file with PYTHON_VERSION=3.11 and REQUIREMENTS=deploy/trace-requirements-legacy.txt.
# The layers below name packages WITHOUT versions: the pin file, passed as a constraint to
# every layer, is the only place a version is written, so the two images cannot drift apart
# in anything but their pins.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim
ARG REQUIREMENTS=deploy/trace-requirements.txt

# The OpenMP runtime, for LightGBM. Its wheel links against the system libgomp.so.1 and,
# unlike XGBoost's and scikit-learn's wheels, does not bundle one, and python:3.12-slim
# (Debian 13) ships none -- checked 2026-12-10, so `import lightgbm` fails here without it.
# ~370 KB; the download measured 4.5 s through this machine's container network, which is the
# path that cannot fetch a large wheel (see deploy/wheels/README.md), so it is not vendored.
# Not version-pinned: the base image is not digest-pinned either, and OMP_NUM_THREADS=1
# below means the runtime's version does not reach a score.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Dependencies, in five layers against one pin file.
#
# Why not one `pip install` of everything: this build has failed twice mid-transfer
# on this link -- once with "Name or service not known", once with a ReadTimeoutError
# from files.pythonhosted.org 135s in, pandas' 12 MB wheel still arriving. With
# --no-cache-dir and a single layer, every retry restarted the whole ~150 MB from
# zero, so the build had no memory of what had already succeeded. Now:
#
#   * five layers, so BuildKit keeps the groups that completed and a retry resumes
#     at the one that failed;
#   * a BuildKit cache mount on pip's HTTP cache, so even a failed layer keeps the
#     wheels it did finish -- the mount is not part of the image, so the image stays
#     the same size as before;
#   * -c on every layer, so no later group can resolve a pin an earlier one already
#     installed (pip resolves each command independently; the constraint file is what
#     keeps five commands equivalent to one);
#   * --retries/--timeout raised, because the defaults (5 retries, 15s read timeout)
#     give up long before a slow mirror finishes a large wheel.
#
# Heaviest group first: it is the one that fails, and putting it first means the
# cheap groups are not redone each time it does.
COPY ${REQUIREMENTS} /tmp/requirements.txt
# Wheels vendored on the host, and an EMPTY directory is a supported state: `install-pinned`
# below uses them only when they are there, so an empty /wheels builds exactly as it did
# before this line existed. No build flag and no second Dockerfile, because a conditional
# COPY is not expressible and two Dockerfiles drift.
#
# This exists because, measured 2026-12-09, container networking on this machine cannot
# download a large wheel at all: the host pulls from PyPI at 2.6 MB/s while a container on
# the default bridge timed out on numpy's 19.2 MB wheel after 71s, and at MTU 1400 was
# still crawling after four minutes. Small metadata requests over the same path succeed,
# which is why three builds failed at a different package each time and read as three
# different problems. See deploy/wheels/README.md for how to populate it.
COPY deploy/wheels /wheels
ENV PIP_CONSTRAINT=/tmp/requirements.txt \
    PIP_RETRIES=10 \
    PIP_TIMEOUT=120
# PIP_FIND_LINKS alone is not enough, and the first attempt proved it: with /wheels fully
# populated, pip read pandas' *metadata* from the local wheel and then downloaded the wheel
# anyway, 12.4 MB at 20.6 kB/s. A find-links entry and an index entry are both candidates
# and pip is free to prefer either, so vendoring that is merely *available* is vendoring
# that silently does nothing. `install` below therefore switches to --no-index when, and
# only when, /wheels holds a wheel: present means authoritative, absent means the index,
# and there is no state in between where a slow network can hide.
# --chmod, because a Windows checkout does not carry the execute bit.
COPY --chmod=0755 deploy/install-pinned /usr/local/bin/install-pinned
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "numpy" "scipy" "pandas"
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "scikit-learn" "imbalanced-learn"
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "matplotlib" "seaborn"
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "pydantic" "nbclient" "nbformat" \
                  "ipykernel" "ipython" "psutil" "ipywidgets"
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "lightgbm" "xgboost-cpu" "optuna"
# Own layer: CatBoost's wheel alone is ~96 MB, so a pin change elsewhere must not re-pull it.
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "catboost" "jinja2"
# Optional pandas formats (ADR-035): small, their own layer so a change never re-pulls CatBoost.
RUN --mount=type=cache,target=/root/.cache/pip \
      install-pinned "tabulate" "openpyxl" "fastparquet"
# PIP_CONSTRAINT points at a build-time path; unset it so it cannot confuse anything
# that shells out to pip at run time (nothing should, but the file is not in the image).
ENV PIP_CONSTRAINT=""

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

# ipywidgets is here for the same reason, found the same way: the image probe
# (realworld/available.py) reported it as the only thing standing between a real notebook
# and an audit. It is pure Python and adds no capability -- the container still runs
# --network=none, so a widget has nothing to talk to and nothing renders.
#
# matplotlib and seaborn are here because real notebooks import them: the first run
# against eight public notebooks returned UNVERIFIABLE on all eight with
# ModuleNotFoundError: No module named 'matplotlib', so the audit never started.
# MPLBACKEND and MPLCONFIGDIR below were already set for matplotlib while the package
# itself was never installed -- the six golden fixtures are notebooks we wrote, and none
# of them plot, so nothing ever exercised it. They add no capability: the container
# still runs --network=none, read-only, non-root and --cap-drop=ALL, and Agg means no
# display is ever opened.
#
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
    SCIKIT_LEARN_DATA=/tmp/sklearn-data \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

# Fail the build, not the audit, if the entry point cannot import.
RUN python -c "import app.audit.trace.container_entry, app.audit.trace.hooks, app.audit.analysis.worker, app.audit.analysis.data_checks, app.audit.analysis.interventions, app.audit.analysis.describe"
# Fail the build if the libraries real notebooks import go missing again, and prove the
# headless backend works here rather than discovering it inside an audit.
RUN python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; import seaborn; plt.figure(); print('plotting ok')"
# Same for gradient boosting, and fit one of each: an import succeeds without libgomp only
# until the first fit, so the import alone would not prove the runtime is there.
RUN python -c "import numpy as np, lightgbm, xgboost; X = np.random.default_rng(0).normal(size=(64, 3)); y = (X[:, 0] > 0).astype(int); lightgbm.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, y); xgboost.XGBClassifier(n_estimators=5).fit(X, y); print('boosting ok')"
# And a 3-trial study, in memory, the way a notebook runs one.
RUN python -c "import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING); s = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0)); s.optimize(lambda t: (t.suggest_float('x', -1, 1)) ** 2, n_trials=3); print('optuna ok', len(s.trials))"
RUN python -c "import numpy as np, catboost; X = np.random.default_rng(0).normal(size=(64, 3)); y = (X[:, 0] > 0).astype(int); m = catboost.CatBoostClassifier(iterations=5, verbose=0, allow_writing_files=False).fit(X, y); print('catboost ok', m.predict(X[:2]).tolist())"
RUN python -c "import pandas as pd; pd.DataFrame({'a': [1]}).style.to_html(); print('jinja2 ok')"
# Fail the build if the hooks would trace less here than they claim. Every library lookup in
# hooks.install() is wrapped in a suppress, which is right for a library the notebook never
# imports and silent for one whose discovery broke: imbalanced-learn 0.10's estimator listing
# imports pytest, and in the legacy image no sampler was traced at all, so an oversample before
# the split came back TRUSTWORTHY (2026-12-17). One leak-carrying method per library, checked
# in the image it ships in, whichever pin file built it.
RUN python -c "from app.audit.trace import hooks; hooks.install(); import sklearn.model_selection as ms; from sklearn.linear_model import LogisticRegression; from imblearn.over_sampling import RandomOverSampler, SMOTE; from imblearn.base import BaseSampler; import lightgbm, xgboost, catboost; checks = {'train_test_split': ms.train_test_split, 'fit_resample': BaseSampler.fit_resample, 'LogisticRegression.fit': LogisticRegression.fit, 'LGBMClassifier.fit': lightgbm.LGBMClassifier.fit, 'XGBClassifier.fit': xgboost.XGBClassifier.fit, 'CatBoostClassifier.fit': catboost.CatBoostClassifier.fit}; missing = [k for k, f in checks.items() if not getattr(f, hooks._MARK, False)]; assert not missing, missing; print('hooks ok', sorted(checks))"

# Kaggle's layout, without rewriting the notebook (ADR-014; ADR-022, amended): a Kaggle notebook
# reads /kaggle/input/<source>/file.csv and writes /kaggle/working by absolute path. The links
# are made here because the rootfs is read-only at run time. /kaggle/input points at
# .kaggle-input beside the notebook, on the read-only /input mount; /kaggle/working at the
# tmpfs. Both dangle, harmlessly, for any case that is not a Kaggle notebook. Must match
# container_entry.KAGGLE_INPUT_DIRNAME and KAGGLE_WORKING_DIR.
RUN mkdir /kaggle \
 && ln -s /input/.kaggle-input /kaggle/input \
 && ln -s /tmp/kaggle-working /kaggle/working

USER 65534:65534
WORKDIR /input
# -P (3.11+): `-m` would otherwise put the working directory first on sys.path, and a
# repository with its own `app/` folder (ADR-033 mounts it) would shadow edml's package.
ENTRYPOINT ["python", "-P", "-m", "app.audit.trace.container_entry"]
