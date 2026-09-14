"""The second process (ADR-001).

`api` serves requests and never does expensive work; `worker` does expensive
work and never serves a request. Everything here is a composition root — it
puts `application`, `agents` and `infrastructure` together and owns the
process lifecycle. None of it is importable *by* those layers, and an
import-linter contract enforces that: if `application` could import the
worker, a request could start a claim loop.
"""
