"""Static leak patterns in ML source code (ADR-030, ADR-031). Reads text; executes nothing.

A regex reads text, not meaning, so every pattern here is a *suspicion*, and ADR-030 measures each
one's precision by hand before its rate is interpreted. Positions matter more than presence: most
leaks are "a step fitted on every row, before the split", so the scanner finds the first split and
asks what came before it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from realworld.discover import SUPERVISED_METRIC, notebook_code

#: A model library the scan counts as "an ML pipeline".
_ML_IMPORT = re.compile(
    r"^\s*(?:from|import)\s+(?:sklearn|xgboost|lightgbm|catboost)\b", re.MULTILINE
)
_FIT = re.compile(r"\.fit\s*\(")
_FIT_ANY = re.compile(r"\.fit(?:_transform)?\s*\(")
_FIT_TRANSFORM = re.compile(r"\.fit_transform\s*\(")
_FIT_RESAMPLE = re.compile(r"\.fit_resample\s*\(")

#: Split calls. A bare `.split(` would also match every string's `.split`, so a fold loop's
#: `.split(` counts only on a splitter-like receiver (`kf`, `skf`, `cv`, `*fold*`, `*split*`).
_SPLITTER_SPLIT = r"\b\w*(?:fold|kf|skf|cv|split|splitter|tss|gkf)\w*\s*\.split\s*\("
_SPLIT = re.compile(
    r"\btrain_test_split\s*\(|\bcross_val_score\s*\(|\bcross_validate\s*\(|" + _SPLITTER_SPLIT,
    re.IGNORECASE,
)
#: Any held-out evaluation at all, for NO_HOLDOUT. Calls only: an unused import is not a split.
_ANY_HOLDOUT = re.compile(
    r"\b(?:train_test_split|KFold|StratifiedKFold|GroupKFold|StratifiedGroupKFold|TimeSeriesSplit"
    r"|ShuffleSplit|StratifiedShuffleSplit|GroupShuffleSplit|LeaveOneOut|RepeatedKFold"
    r"|RepeatedStratifiedKFold|cross_val_score|cross_validate|cross_val_predict|GridSearchCV"
    r"|RandomizedSearchCV|HalvingGridSearchCV)\s*\(|" + _SPLITTER_SPLIT,
    re.IGNORECASE,
)

_SUPERVISED_STEP = re.compile(
    r"\b(?:SelectKBest|SelectPercentile|RFE|RFECV|SelectFromModel|TargetEncoder)\s*\("
)
_UNSUPERVISED_STEP = re.compile(
    r"\b(?:StandardScaler|MinMaxScaler|RobustScaler|MaxAbsScaler|Normalizer|SimpleImputer"
    r"|KNNImputer|IterativeImputer|OneHotEncoder|OrdinalEncoder|PCA|PolynomialFeatures"
    r"|QuantileTransformer|PowerTransformer)\s*\("
)
#: The test partition handed to training: early stopping or validation on it, or a search on it.
_TEST_IN_TRAINING = re.compile(
    r"eval_set\s*=\s*\[[^\]]*\b\w*test\w*"
    r"|validation_data\s*=\s*\(\s*\w*test\w*"
    r"|(?:GridSearchCV|RandomizedSearchCV)\b[\s\S]{0,400}?\.fit\s*\(\s*\w*test\w*",
    re.IGNORECASE,
)

# --- ADR-031 ---------------------------------------------------------------------------------
_FIT_ON_TEST = re.compile(
    r"\.(?:fit|fit_transform|fit_resample|partial_fit)\s*\(\s*\w*test\w*", re.IGNORECASE
)
_DATES = re.compile(r"\bto_datetime\s*\(|\bparse_dates\s*=|\.dt\.\w+")
#: A shuffled split: `train_test_split` without `shuffle=False`, or a `KFold(shuffle=True)`.
_TTS_CALL = re.compile(r"\btrain_test_split\s*\((?:[^()]|\([^()]*\))*\)")
_SHUFFLED_KFOLD = re.compile(r"\bKFold\s*\([^)]*shuffle\s*=\s*True")
_NO_SHUFFLE = re.compile(r"shuffle\s*=\s*False")
_TIME_SPLIT = re.compile(r"\bTimeSeriesSplit\b")
#: A validation partition by name; `val` alone would match `eval_set`, `interval`, `value`.
_VALIDATION_NAME = re.compile(
    r"\b\w*_(?:val|valid|validation|dev|holdout)\b|\b(?:val|valid|validation|dev|holdout)_\w+",
    re.IGNORECASE,
)
_FOR = re.compile(r"^(?P<indent>[ \t]*)for\b.*:\s*$", re.MULTILINE)
_BEST_COMPARE = re.compile(r"(?:[<>]=?\s*\w*best\w*|\w*best\w*\s*[<>]=?|\bmax\s*\()", re.IGNORECASE)
_TEST_NAME = re.compile(r"\b\w*test\w*", re.IGNORECASE)
_CURVE_ON_TEST = re.compile(
    r"\b(?:precision_recall_curve|roc_curve)\s*\(\s*\w*test\w*", re.IGNORECASE
)
_ARG_PICK = re.compile(r"\barg(?:max|min)\s*\(")


def _loop_bodies(code: str):
    """(start offset, body text) of every `for` loop, by indentation."""
    lines = code.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    for i, line in enumerate(lines):
        head = _FOR.match(line)
        if head is None:
            continue
        indent = len(head.group("indent").expandtabs())
        body = []
        for nxt in lines[i + 1 :]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= indent:
                break
            body.append(nxt)
        yield offsets[i], "".join(body)


def _selects_on_test(code: str) -> int | None:
    if _VALIDATION_NAME.search(code):
        return None
    for at, body in _loop_bodies(code):
        scored = any(
            SUPERVISED_METRIC.search(ln) and _TEST_NAME.search(ln) for ln in body.splitlines()
        )
        if scored and _BEST_COMPARE.search(body):
            return at
    return None


def _random_split_on_time(code: str) -> int | None:
    if not _DATES.search(code) or _TIME_SPLIT.search(code):
        return None
    for call in _TTS_CALL.finditer(code):
        if not _NO_SHUFFLE.search(call.group(0)):
            return call.start()
    match = _SHUFFLED_KFOLD.search(code)
    return match.start() if match else None


_PRACTICES = {
    "pipeline": re.compile(r"\bPipeline\s*\(|\bmake_pipeline\s*\("),
    "imblearn_pipeline": re.compile(r"imblearn\.pipeline|from\s+imblearn\.pipeline\s+import"),
    "cross_validation": re.compile(
        r"cross_val_score|cross_validate|cross_val_predict|KFold|GridSearchCV|RandomizedSearchCV"
    ),
    "stratify": re.compile(r"stratify\s*="),
    "time_series_split": re.compile(r"\bTimeSeriesSplit\b"),
    "group_split": re.compile(r"\bGroupKFold\b|\bGroupShuffleSplit\b|\bStratifiedGroupKFold\b"),
}

LEAKS = (
    "RESAMPLE_BEFORE_SPLIT",
    "SUPERVISED_STEP_BEFORE_SPLIT",
    "UNSUPERVISED_STEP_BEFORE_SPLIT",
    "TEST_SET_IN_TRAINING",
    "NO_HOLDOUT",
    "FIT_ON_TEST",
    "RANDOM_SPLIT_ON_TIME_DATA",
    "SELECT_ON_TEST",
    "THRESHOLD_ON_TEST",
)


@dataclass(frozen=True)
class Scan:
    qualifies: bool
    leaks: frozenset[str] = frozenset()
    practices: frozenset[str] = frozenset()
    #: Character offsets of each leak's evidence in the scanned code, for the hand check.
    evidence: dict[str, int] = field(default_factory=dict)


def code_of(raw: str, *, notebook: bool) -> str:
    """Code only: a notebook's code cells, then every comment line removed."""
    code = notebook_code(raw) if notebook else raw
    return "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("#"))


def first_split(code: str) -> int | None:
    match = _SPLIT.search(code)
    return match.start() if match else None


def _before(pattern: re.Pattern[str], code: str, limit: int) -> int | None:
    match = pattern.search(code, 0, limit)
    return match.start() if match else None


def scan(code: str) -> Scan:
    """Which leak patterns and practices this source shows. `code` is already `code_of`'d."""
    if not (_ML_IMPORT.search(code) and _FIT.search(code) and SUPERVISED_METRIC.search(code)):
        return Scan(qualifies=False)
    leaks: dict[str, int] = {}
    split = first_split(code)
    if split is not None:
        if (at := _before(_FIT_RESAMPLE, code, split)) is not None:
            leaks["RESAMPLE_BEFORE_SPLIT"] = at
        step = _before(_SUPERVISED_STEP, code, split)
        if step is not None and _before(_FIT_ANY, code, split) is not None:
            leaks["SUPERVISED_STEP_BEFORE_SPLIT"] = step
        step = _before(_UNSUPERVISED_STEP, code, split)
        if step is not None and _before(_FIT_TRANSFORM, code, split) is not None:
            leaks["UNSUPERVISED_STEP_BEFORE_SPLIT"] = step
    if (match := _TEST_IN_TRAINING.search(code)) is not None:
        leaks["TEST_SET_IN_TRAINING"] = match.start()
    if not _ANY_HOLDOUT.search(code):
        metric = SUPERVISED_METRIC.search(code)
        leaks["NO_HOLDOUT"] = metric.start() if metric else 0
    if (match := _FIT_ON_TEST.search(code)) is not None:
        leaks["FIT_ON_TEST"] = match.start()
    if (at := _random_split_on_time(code)) is not None:
        leaks["RANDOM_SPLIT_ON_TIME_DATA"] = at
    if (at := _selects_on_test(code)) is not None:
        leaks["SELECT_ON_TEST"] = at
    curve = _CURVE_ON_TEST.search(code)
    if curve is not None and _ARG_PICK.search(code, curve.end()):
        leaks["THRESHOLD_ON_TEST"] = curve.start()
    practices = frozenset(name for name, rx in _PRACTICES.items() if rx.search(code))
    return Scan(qualifies=True, leaks=frozenset(leaks), practices=practices, evidence=leaks)
