"""Stages that need the captured objects, and therefore run in a sandbox.

`models` and `runner` are parent-side (JSON only, no pickle). `worker` is the
one process that opens `capture.pkl`; locally it is a subprocess, with
`--docker` it is a container (ADR-015, Rule 1; ADR-017).
"""
