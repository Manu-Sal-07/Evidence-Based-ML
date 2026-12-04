"""Stage 3 of the audit: turn a trace (and later the captured data) into
`Hypothesis` objects, each tied to one allow-listed intervention.

Inspection proposes; it never decides. A hypothesis is a claim to be tested by
an intervention run (week 3), and only the measured result of that run can
make a finding CONFIRMED (ADR-014).
"""
