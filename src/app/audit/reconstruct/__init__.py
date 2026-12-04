"""Stage 2 of the audit: rebuild the user's pipeline from the trace and replay
it unchanged, to check that the reconstruction is faithful (ADR-014).

`plan.py` is pure and runs anywhere. `replay.py` loads the capture artifact, so
it runs only inside the analysis worker (ADR-015, Rule 1).
"""
