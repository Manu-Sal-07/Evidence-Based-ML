# Repository selection for the real-notebook run

Recorded **before** any notebook was read, which is the method (`realworld/discover.py`): the
sample is chosen at the repository level, then a mechanical filter decides which of their
notebooks can run here, then every one that passes is audited. Selecting on a suspicion that a
notebook is flawed would make the measured inflation rate meaningless.

Chosen 2026-12-09, on three criteria only: a permissive licence read from the GitHub API, a
public reputation that makes the notebooks worth auditing, and a plausible chance of
`sklearn`-style supervised evaluation (checked from the repository's purpose, not its contents).

| Repository | Licence | Why |
| --- | --- | --- |
| `jakevdp/PythonDataScienceHandbook` | MIT | Widely used data-science text; sklearn chapters |
| `ageron/handson-ml3` | Apache-2.0 | The most-read applied ML book's notebooks |
| `rasbt/machine-learning-book` | MIT | Established ML text, heavy on evaluation protocol |
| `microsoft/ML-For-Beginners` | MIT | A different audience: beginner curriculum, not a book |
| `amueller/introduction_to_ml_with_python` | — | Co-authored by a scikit-learn core developer |

## Rejected, and why

- **`justmarkham/scikit-learn-videos`** — no licence. `discover.py` refused it automatically. No
  licence means no permission, and even a hash-pinned reference should name real terms.
- **`rasbt/python-machine-learning-book-3rd-edition`** — dropped after the first pass, because it
  and `rasbt/machine-learning-book` are **two editions of the same book by the same author**, and
  the first run took `ch03`, `ch06` and `ch07` from both. That is three chapters counted twice, a
  sixth of the sample. Filename deduplication is within-repository only, and widening it across
  repositories would be wrong in general (`ch03.ipynb` is a generic name), so the fix belongs
  here, at selection. The newer edition is kept.
- **`ageron/handson-ml2`** — same objection: an earlier edition of `handson-ml3`.
- **`trekhleb/homemade-machine-learning`** — included in the first pass and contributed **zero**
  auditable notebooks (it implements algorithms from scratch and reads local CSVs). Recorded
  rather than quietly dropped: a repository that yields nothing is a fact about the sample.

## The limit to carry into the write-up

These are repositories written by people **explaining** machine learning. They are biased toward
correct evaluation compared with typical practitioner work on Kaggle. **Inflation found here
means more than it would on a random Kaggle notebook; inflation absent here means considerably
less.** This sample cannot support "most real notebooks are sound".

---

## Second pass, chosen 2026-12-09 (before reading any of their notebooks)

The first pass produced 127 notebooks and only **19 candidates**, and the reason was not the
image or the licences:

| Excluded for | Notebooks |
| --- | --- |
| no train/test split or cross-validation — no protocol to correct | 99 |
| no supervised metric — no claimed score to inflate | 8 |
| fetches data at run time — the trace container has no network | 11 |
| imports TensorFlow | 1 |
| **candidates** | **8 self-contained** |

78% of the sample was excluded because it is a chapter about NumPy, pandas or plotting. That is
a fact about the *repositories*, not about notebooks: four books and one curriculum, and a book
spends most of its pages before it reaches a model. Selecting individual notebooks to fix this
would break the method, so the fix is at the repository level, which is where selection happens.

These are added for **yield per repository** and to narrow a bias the section above already
names: everything in the first pass was written by someone explaining machine learning.

| Repository | Why | What it answers |
| --- | --- | --- |
| `susanli2016/Machine-Learning-with-Python` | Applied sklearn notebooks, one model per notebook | High split-and-metric density |
| `WillKoehrsen/Data-Analysis` | Practitioner/Kaggle-style analysis, not a textbook | The textbook bias, directly |
| `rasbt/stat451-machine-learning-fs20` | A course *about model evaluation* | Notebooks whose subject is the protocol |
| `justmarkham/DAT8` | Data-science course, sklearn throughout | A teaching-but-not-a-book register |
| `amueller/introduction_to_ml_with_python` | Listed in the first pass but **never queried** — it contributed 0 of the 127 | Recorded so the sample is not quietly short one repository |

Licences are still read from the GitHub API by `discover.py` and an unlicensed repository is
still refused automatically; none of the five is admitted here on an assumed licence.

**What this does not change.** The exclusion rules are untouched. A notebook with no held-out
evaluation is still skipped, because there is no claimed score to inflate and so nothing this
tool could measure. Widening the pool changes how many notebooks reach the filter, never what
the filter accepts.
