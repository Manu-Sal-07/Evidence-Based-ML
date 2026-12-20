# ADR-031: The leaks a textbook scan misses, on the same GitHub sample

**Status:** Accepted · 2026-12-20 · Pre-registered: written and committed before the new patterns
were run on any collected file.
**Result (2026-12-20):** verified leaks of these four kinds per 300 files: agent 3, recent human 5,
pre-ChatGPT 12. FIT_ON_TEST and RANDOM_SPLIT_ON_TIME_DATA fail the precision bar. See
[agent-code-scan.md](../benchmark/agent-code-scan.md#adr-031-four-non-textbook-patterns-same-900-files-2026-12-20).

## Context

ADR-030 found the textbook leaks (resampling or a transformer before the split) rare, and **no more
common in agent-marked code than in recent human code** (`docs/benchmark/agent-code-scan.md`).
That leaves the question Sri asked on 2026-12-20: which problems *are* common, in agent code or in
human code? ADR-030 also taught one lesson the hard way. The scanner's precision on agent code was
4 of 12, against 14 of 15 on 2019–22 code, because agents package the same steps in classes and
`Pipeline`s. A comparison built on pooled precision would have reported a fourfold agent excess
that did not exist.

## Decision

Scan **the same 900 files** (ADR-030's first 300 per group) for four new patterns. Each one leaks
information from the evaluation data into the reported score, without either of the steps ADR-030
looked for:

1. **FIT_ON_TEST**: a `.fit(`, `.fit_transform(`, `.fit_resample(` or `.partial_fit(` whose first
   argument is a name containing `test`.
2. **RANDOM_SPLIT_ON_TIME_DATA**: the file parses dates (`pd.to_datetime`, `parse_dates=`,
   `.dt.` accessors), splits with `train_test_split` or a shuffled `KFold`, does not pass
   `shuffle=False`, and never uses `TimeSeriesSplit`.
3. **SELECT_ON_TEST**: inside a `for` loop, a supervised metric is computed on a `test` name and
   compared with a running best (`>`/`<`/`max(` against a name containing `best`), and the file
   has no validation name (`val`, `valid`, `dev`, `holdout`).
4. **THRESHOLD_ON_TEST**: `precision_recall_curve(` or `roc_curve(` on a `test` name, followed by
   an `argmax`/`argmin` that picks a threshold.

**Files are cached locally** under the ignored `realworld/results/agent_scan/code/`, so a new
pattern rescans in seconds instead of re-downloading. Nothing is committed but
repository/sha/path.

**Precision is measured per group, not pooled** (ADR-030's lesson). For each pattern and group,
up to 10 random flagged files are checked by hand, mixed together with the group hidden, and the
judgments are saved before the key is opened. A flag is correct only if the leak happens in the
code as it runs, and the named data is what the reported score is computed on.

- A pattern whose precision is below 0.7 **in any group with at least 5 flags** is reported but
  not interpreted.
- For an interpreted pattern, the rate is the raw rate × that group's precision. When a group has
  10 or fewer flags, every flag is checked and the count of verified flags is reported instead.
- The key comparison remains **A vs B**. Intervals are Wilson intervals.

## Consequences

- If a pattern is common in A *and* B, it is what an agent experiment (and edml's own checks)
  should be built around, whoever writes the code.
- Static patterns still cannot see post-outcome columns, duplicate rows across the split, or
  entities split across train and test. Only running the code shows those. This ADR does not
  close that gap.
- Patterns 3 and 4 are shapes, not exact syntax. Low precision is a possible outcome and would be
  reported as plainly as ADR-030's NO_HOLDOUT was.
