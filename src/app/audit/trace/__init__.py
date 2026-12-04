"""Stage 1 of the audit: run the user's code once and record what it did.

`hooks` runs inside the user's process; `script_runner` and (week 1)
`notebook_runner` start that process. Nothing here unpickles anything
(ADR-015, Rule 1).
"""
