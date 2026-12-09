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
