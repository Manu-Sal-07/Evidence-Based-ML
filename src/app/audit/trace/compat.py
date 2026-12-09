"""Environment compatibility for notebooks older than the pinned libraries.

This module exists for one narrow problem and is deliberately hard to widen.

The trace image pins matplotlib 3.10 so that "same notebook, same image, same numbers"
means something (ADR-017). matplotlib 3.6 renamed every bundled seaborn style --
`seaborn-whitegrid` became `seaborn-v0_8-whitegrid` -- kept the old names working through
3.7, and removed them in 3.8. So a notebook whose second cell says

    plt.style.use("seaborn-whitegrid")

raises `OSError: 'seaborn-whitegrid' is not a valid package style` and never reaches its
model. Three of the first eight real notebooks audited failed exactly there, one of them
after already reporting a 0.96 accuracy we could have checked.

**Why this is not rewriting user code (ADR-014).** It does not touch the notebook. It
restores names matplotlib itself provided, under a rule with a hard limit: an alias is added
only where matplotlib performed that rename, and only between a style and its own renamed
self. A style selects colours, fonts and grid lines. It cannot change a split, a fit or a
metric, so no aliased name can move a number this tool measures. Nothing else is shimmed --
a notebook that needs a removed *function* still fails, and should, because that could.

The alternative was to record UNVERIFIABLE on a notebook whose only sin is being older than
our pin, which would have reported a limitation of our image as a property of their work.
"""

from __future__ import annotations

from typing import Any

#: The bundled seaborn styles matplotlib renamed in 3.6 and removed in 3.8. The list is the
#: rename itself: `<old>` -> `seaborn-v0_8<suffix>`. Closed on purpose.
_SEABORN_SUFFIXES = (
    "",
    "-bright",
    "-colorblind",
    "-dark",
    "-dark-palette",
    "-darkgrid",
    "-deep",
    "-muted",
    "-notebook",
    "-paper",
    "-pastel",
    "-poster",
    "-talk",
    "-ticks",
    "-white",
    "-whitegrid",
)


def install_matplotlib_style_aliases() -> list[str]:
    """Point each pre-3.6 seaborn style name at its renamed self. Returns what it aliased.

    Silent when matplotlib is absent or already provides the name: an alias is only ever
    added for a name that would otherwise raise, and never overwrites a real style.
    """
    try:
        # Ignored for the type checker and guarded at run time, rather than added as a dev
        # dependency: matplotlib lives in the trace image, never in the server or the dev
        # environment, and installing it to satisfy mypy would put a plotting library in
        # the API process. (This comment must not begin with the words mypy reads as a
        # type comment, which is why it is worded the long way round.)
        import matplotlib.style as mplstyle  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001 - a missing or broken matplotlib is not this module's business
        return []

    library: dict[str, Any] = getattr(mplstyle, "library", {})
    added: list[str] = []
    for suffix in _SEABORN_SUFFIXES:
        old, new = f"seaborn{suffix}", f"seaborn-v0_8{suffix}"
        if old in library or new not in library:
            continue
        library[old] = library[new]
        added.append(old)
    if added:
        # `available` is a separate list built from the library at import time.
        available = getattr(mplstyle, "available", None)
        if isinstance(available, list):
            available.extend(name for name in added if name not in available)
    return added
