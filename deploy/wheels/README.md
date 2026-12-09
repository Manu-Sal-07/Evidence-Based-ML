# Vendored wheels for the trace image — optional, and empty in git

`deploy/trace.Dockerfile` sets `PIP_FIND_LINKS=/wheels` and copies this directory in, so pip
prefers a wheel from here and reaches the index only for what is missing. **An empty directory is
a supported state**: the build then behaves exactly as it did before this existed. There is no
build flag and no second Dockerfile, because a conditional `COPY` is not expressible and two
Dockerfiles drift.

Populate it when the build cannot download — which on this machine is not hypothetical. Measured
2026-12-09: the host pulls from PyPI at **2.6 MB/s**, while a container on the default bridge
could not fetch numpy's 19.2 MB wheel **at all** (`ReadTimeoutError` from
`files.pythonhosted.org` after 71 s; a bridge at MTU 1400 was still crawling after four minutes).
Small metadata requests over the same path succeed, which is why three builds failed at a
different package each time and looked like three different problems. The host fetched all 59
wheels in 44 s.

```sh
uv run --no-project --with pip python -m pip download \
  --dest deploy/wheels --only-binary=:all: \
  --platform manylinux2014_x86_64 \
  --platform manylinux_2_17_x86_64 \
  --platform manylinux_2_28_x86_64 \
  --python-version 3.12 --implementation cp --abi cp312 \
  -r deploy/trace-requirements.txt
```

The platform and ABI flags are required and not cosmetic: without them a Windows or macOS host
downloads wheels for its own platform, the `COPY` succeeds, and pip then ignores every one of them
and silently falls back to the network — a vendoring step that appears to have worked and did
nothing.

`.gitignore` excludes `*.whl` here. These are third-party binaries under their own licences and
this repository does not redistribute them (the same rule `realworld/` follows for notebooks:
provenance by reference, never a copy). `deploy/trace-requirements.txt` is the pin; this directory
is only a cache of it.
