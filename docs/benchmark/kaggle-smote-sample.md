# Clause 3 on a pre-screened sample (ADR-026)

**Status:** pre-registered 2026-12-17. The rule lives in
[ADR-026](../decisions/026-clause-3-on-a-pre-screened-sample.md) and was committed before any
notebook was listed. Results are appended below only after the run.

---

## Sample 1 — 2026-12-17

Listing: `kaggle kernels list --search smote --kernel-type notebook --sort-by voteCount
--page-size 100 -v` (`--language python` is rejected by the API; see ADR-026's amendment).

| Stage | Count |
| --- | --- |
| Listed | 100 |
| Not Python (55 R Markdown, 11 R) | 66 |
| Python, no resampling before the first split | 34 |
| Of which use the removed `fit_sample` name | 13 |
| **Passed the pre-screen** | **0** |

Nothing was audited. The listing's mechanics, not any audit result, motivated sample 2.
