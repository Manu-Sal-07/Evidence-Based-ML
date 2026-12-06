"""Runs inside the Deepchecks virtualenv, never in the project's.

Deepchecks 0.19 needs scikit-learn <1.6 and numpy <2, which the project cannot adopt, so it is
installed into its own environment (`benchmark/requirements-deepchecks.txt`) and driven through
files: this script reads `train.csv` and `test.csv` (target column `label`), runs the
train/test validation suite, and prints one JSON list of `{"header": ..., "passed": bool|null}`.
Nothing here imports the project.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def main(directory: str) -> None:
    import pandas as pd
    from deepchecks.tabular import Dataset
    from deepchecks.tabular.suites import train_test_validation

    folder = Path(directory)
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    result = train_test_validation().run(
        Dataset(train, label="label", cat_features=[]),
        Dataset(test, label="label", cat_features=[]),
        with_display=False,
    )
    rows = []
    for item in result.results:
        header = getattr(item, "header", None) or type(item).__name__
        if type(item).__name__ == "CheckFailure":
            rows.append({"header": str(header), "passed": None})
            continue
        conditions = item.conditions_results
        rows.append({"header": str(header), "passed": all(c.is_pass() for c in conditions)})
    print("RESULT:" + json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1])
