# ADR-027: An older trace image, used only for notebooks that cannot run in the current one

**Status:** Accepted · 2026-12-17 · Extends ADR-017 (the trace image) and ADR-014 (never rewrite
user code). Made during ADR-026's run and subject to its "fixes made during the run" rule: every
verdict that depended on it is marked in `docs/benchmark/kaggle-smote-sample.md`.

## Context

Of the 16 notebooks audited in ADR-026's second sample, **10 never finished in the trace image**,
and none of the 10 failed on anything edml does. Each stopped on a library API that has since
been removed:

| Error | Removed in |
| --- | --- |
| `countplot() got multiple values for argument 'data'`, `barplot()` positional | seaborn 0.12 |
| `cannot import name 'plot_confusion_matrix'` | scikit-learn 1.2 |
| `OneHotEncoder(sparse=)` | scikit-learn 1.4 |
| `LogisticRegression(multi_class=)` | scikit-learn 1.7 |
| `cannot import name 'display' from 'IPython.core.display'` | IPython 9 |
| `plotly.figure_factory.create_annotated_heatmap` | plotly 6 (both images; now pinned) |

These notebooks are not broken. They are old, written against Kaggle's 2021–2023 image. An audit
that can only read notebooks written this year has a small and shrinking population, and the
notebooks most likely to carry a learner's leak (popular tutorials from a few years ago) are
exactly the ones it loses.

## Options

1. **Rewrite the calls** (`plot_confusion_matrix` → `ConfusionMatrixDisplay`, add keywords).
   Refused by ADR-014: the audit would then measure code the user never ran, and a shim that is
   subtly wrong changes a score.
2. **Report UNVERIFIABLE and move on.** Honest, and it is what happened. But it says "edml cannot
   read this" about notebooks it could read in the environment they were written for.
3. **Run them in that environment.** A second trace image with the libraries of that era, tried
   only when the current one cannot run the notebook.

## Decision

Option 3.

**One Dockerfile, two pin files.** `deploy/trace.Dockerfile` takes `PYTHON_VERSION` and
`REQUIREMENTS` build arguments; its install layers name packages without versions, so a pin file
is the only place a version is written and the two images cannot drift in anything else. The
legacy pins (`deploy/trace-requirements-legacy.txt`) are Python 3.11, scikit-learn 1.1.3 (the
last with `plot_confusion_matrix`, the first with 3.11 wheels), pandas 1.5.3, numpy 1.23.5,
seaborn 0.11.2, matplotlib 3.7.5, imbalanced-learn 0.10.1, LightGBM 3.3.5. Same sandbox flags,
same hooks, same analysis code: the audit code had to run on both, and the build proves it does.

**The selection rule** (`app/audit/environments.py`, `DockerEnvironments`), and the only one:

- The current image is always tried first.
- The legacy image is tried **only if the notebook did not run to completion**, and not on a
  timeout (a second run would only double the wait).
- The first image in which it completes is used for every later step. The analysis unpickles what
  the trace wrote, so it must run in the same image; one object plays both roles so the two
  cannot disagree.
- If neither completes, the current image's failure is the one reported.
- A legacy image that was never built is skipped, not an error.

**Nothing about a score, a finding or a verdict enters the choice**, so the older image can never
be chosen because it makes a notebook look better or worse. The report always says when it was
used and why (`PipelineTrace.environment_note`, copied into the notes).

### Found while building it: a sampler blind spot, and a build check against the class of bug

The first legacy run returned **TRUSTWORTHY** for a notebook that calls
`RandomOverSampler().fit_resample` on every row before `train_test_split`, a textbook leak.
The cause was in the hooks, not the image's pins: they found imbalanced-learn's estimators through
`imblearn.utils.testing.all_estimators`, a test helper that in 0.10 imports pytest at module
level. Without pytest the import raised, a `contextlib.suppress(Exception)` swallowed it, and
**not one sampler was traced**. The leak was invisible, so the audit could not doubt it.

Two fixes:

- The hooks also walk imbalanced-learn's public modules (concrete `BaseEstimator`s only, so no
  abstract base is double-wrapped and no helper is newly traced). In the current image this adds
  nothing to the classes already traced, which the unchanged benchmark confirms.
- **The Dockerfile now fails the build if the hooks do not wrap one leak-carrying method per
  library** (`train_test_split`, `fit_resample`, and `fit` on scikit-learn, LightGBM, XGBoost and
  CatBoost). Every library lookup in `hooks.install()` sits inside a suppress, which is right for
  a library a notebook never imports and silent for one whose discovery broke. Rebuilt with the
  old hooks, the legacy image fails this check with `AssertionError: ['fit_resample']`.

## Consequences

- A notebook that runs in neither image is still UNVERIFIABLE, and some will be: no single era
  covers everything (one notebook in the sample needs `HistGradientBoostingClassifier(class_weight=)`,
  added in scikit-learn 1.2, *and* `plot_confusion_matrix`'s era elsewhere is 1.1). A third image
  is possible under the same rule, but is not built until a measured need justifies it.
- The legacy image is ~1 GB more on disk and one more build. It is optional: without it the
  audit behaves exactly as before.
- Its versions are frozen and will not get security updates. That is acceptable only because
  everything it runs is already treated as hostile: `--network=none`, read-only rootfs, non-root,
  `--cap-drop=ALL`, resource limits (ADR-005, ADR-017).
- Tests: `tests/unit/test_environments.py` (the rule, with fake runners),
  `tests/integration/test_docker_environments.py` (an old notebook that oversamples before its
  split is run, traced and analysed in the legacy image and called INFLATED; a current notebook
  never reaches it), `tests/unit/test_trace_hooks.py::test_samplers_are_traced_when_imblearns_test_helper_cannot_import`.
