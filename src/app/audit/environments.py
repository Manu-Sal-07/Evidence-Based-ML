"""Trace images tried in order: the current one, then older library stacks (ADR-027).

A public notebook is written against the libraries of its day. Of ADR-026's second sample, 10 of
16 never finished in the current image, each on an API since removed (seaborn's positional
arguments, scikit-learn's `plot_confusion_matrix`, `OneHotEncoder(sparse=)`). They are not
broken notebooks; they are old ones, and rewriting them is ruled out (ADR-014).

The rule that picks the image, and the only one:

* The first image is always tried first.
* The next is tried **only when the notebook did not run to completion** in the previous one,
  and not when it timed out (a second run would only double the wait).
* The first image in which it completes is used for everything after, so the analysis, which
  unpickles what the trace wrote, always runs in the image that wrote it.
* If none completes, the first image's failure is the one reported.

Nothing about a score, a finding or a verdict enters the choice, so an older image can never be
picked because it makes a notebook look better. The report says which image was used and why.

One object plays both roles (`TraceRunner` and `AnalysisRunner`) because they must agree on the
image; two objects would need a shared state that could drift.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from app.audit.analysis.models import (
    FIDELITY_TOLERANCE,
    DescribeResult,
    InterveneRequest,
    InterveneResult,
    ReplayResult,
)
from app.audit.analysis.runner import DockerAnalysisRunner
from app.audit.reconstruct.plan import ReconstructionPlan
from app.audit.trace.docker_runner import DEFAULT_IMAGE, DockerTraceRunner, TraceLimits
from app.audit.trace.model import PipelineTrace

#: Built from the same Dockerfile with deploy/trace-requirements-legacy.txt (ADR-027).
LEGACY_IMAGE = "evidence-driven-ml-trace:legacy"
DEFAULT_IMAGES = (DEFAULT_IMAGE, LEGACY_IMAGE)


def image_exists(image: str) -> bool:
    """A fallback image that was never built is skipped, not an error: it is optional."""
    done = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["docker", "image", "inspect", image],  # noqa: S607
        capture_output=True,
        check=False,
    )
    return done.returncode == 0


class DockerEnvironments:
    def __init__(
        self,
        images: Sequence[str] = DEFAULT_IMAGES,
        *,
        limits: TraceLimits | None = None,
        analysis_memory_mb: int = 2048,
        available: Callable[[str], bool] = image_exists,
        tracers: Sequence[DockerTraceRunner] | None = None,
        analysts: Sequence[DockerAnalysisRunner] | None = None,
        root: Path | None = None,
    ) -> None:
        if not images:
            raise ValueError("at least one trace image is needed")
        self._images = tuple(images)
        self._available = available
        self._tracers = tuple(
            tracers or [DockerTraceRunner(image=i, limits=limits, root=root) for i in self._images]
        )
        self._analysts = tuple(
            analysts
            or [
                DockerAnalysisRunner(image=i, memory_mb=analysis_memory_mb, root=root)
                for i in self._images
            ]
        )
        self._root = root
        self._chosen: int | None = None

    @property
    def image(self) -> str | None:
        """The image in use, once the first trace has chosen it."""
        return None if self._chosen is None else self._images[self._chosen]

    # --- TraceRunner ---------------------------------------------------------------------------

    def run(self, target: Path, seed_offset: int = 0) -> PipelineTrace:
        if self._root is not None:
            # The trace had the target's own folder on sys.path too, so a class it defined
            # may be pickled under a module name relative to that folder.
            folder = target.resolve().parent.relative_to(self._root.resolve()).as_posix()
            for analyst in self._analysts:
                analyst.code_dirs = (folder,)
        if self._chosen is not None:
            return self._tracers[self._chosen].run(target, seed_offset)
        first = self._tracers[0].run(target, seed_offset)
        if first.ok or first.timed_out:
            self._chosen = 0
            return first
        why = first.error or "unknown error"
        tried: list[str] = []
        for index in range(1, len(self._images)):
            image = self._images[index]
            if not self._available(image):
                continue
            trace = self._tracers[index].run(target, seed_offset)
            if trace.ok:
                first.discard_artifacts()
                self._chosen = index
                return trace.model_copy(
                    update={
                        "environment_note": (
                            f"ran in the older trace image {image}, because in "
                            f"{self._images[0]} the notebook stopped with: {why}"
                        )
                    }
                )
            tried.append(f"{image} ({trace.error or 'unknown error'})")
            trace.discard_artifacts()
        self._chosen = 0
        if not tried:
            return first
        return first.model_copy(
            update={"environment_note": "it did not complete in " + "; ".join(tried) + " either"}
        )

    # --- AnalysisRunner: always the image the trace ran in -------------------------------------

    def _analyst(self) -> DockerAnalysisRunner:
        return self._analysts[self._chosen or 0]

    def replay(
        self,
        artifact_dir: Path,
        plan: ReconstructionPlan,
        tolerance: float = FIDELITY_TOLERANCE,
        *,
        entity_columns: list[str] | None = None,
    ) -> ReplayResult:
        return self._analyst().replay(artifact_dir, plan, tolerance, entity_columns=entity_columns)

    def intervene(self, artifact_dir: Path, request: InterveneRequest) -> InterveneResult:
        return self._analyst().intervene(artifact_dir, request)

    def describe(self, artifact_dir: Path, plan: ReconstructionPlan) -> DescribeResult:
        return self._analyst().describe(artifact_dir, plan)
