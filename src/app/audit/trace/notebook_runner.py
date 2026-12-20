"""Run a notebook once under the trace hooks, with a hard time budget.

The parent process (this one) never executes user code. A Jupyter **kernel**
does, in its own process, and that kernel is the "trace runner" ADR-016 names.
Three things make this safe to rely on, all decided in ADR-015, Rule 3:

1. **A hidden first cell installs the hooks.** Not `sitecustomize`, not
   `PYTHONSTARTUP`: neither is reliable on Windows. The cell runs before any
   user cell, so `from sklearn... import train_test_split` binds the patched
   function. It is injected into an in-memory copy; the user's file on disk is
   never modified.
2. **Two budgets.** `cell_timeout` bounds one cell (nbclient's own mechanism);
   `total_timeout` bounds the whole run via a watchdog, because a notebook of
   many individually-fine cells can still run for hours.
3. **On any exit path the kernel's whole process tree is killed**, not just
   the kernel. `Popen` and multiprocessing children, and joblib workers, are
   descendants of the kernel, and on Windows killing a parent does not kill
   its children. A timeout that leaves an orphaned 16-core job running is not
   a timeout.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nbformat
import psutil
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

#: Marker so tooling can tell the injected cell from the user's.
HIDDEN_CELL_TAG = "edml-trace-setup"


@dataclass
class NotebookRunResult:
    ok: bool
    timed_out: bool = False
    error: str | None = None
    #: Text the notebook printed, in cell order. Where the claimed score is read from.
    stdout: str = ""
    cells_run: int = 0
    notes: list[str] = field(default_factory=list)


def _setup_cell_source(trace_out: Path, seed_offset: int = 0) -> str:
    return (
        "import os\n"
        'os.environ.setdefault("MPLBACKEND", "Agg")\n'
        # Restore the seaborn style names matplotlib renamed in 3.6 and removed in 3.8.
        # A style cannot move a metric, and without this a notebook older than our pin
        # dies on `plt.style.use("seaborn-whitegrid")` before it reaches its model.
        # See app/audit/trace/compat.py for why this is not rewriting user code.
        # The kernel puts the notebook's folder on sys.path; a folder holding its own `app/`
        # would shadow edml's package, so it is taken off for these imports and put back.
        "import sys as _edml_sys\n"
        "_edml_path = list(_edml_sys.path)\n"
        "_edml_sys.path[:] = [p for p in _edml_path if p not in ('', '.', os.getcwd())]\n"
        "from app.audit.trace import compat as _edml_compat\n"
        "_edml_compat.install_matplotlib_style_aliases()\n"
        "del _edml_compat\n"
        "from app.audit.trace import hooks as _edml_hooks\n"
        f"_edml_hooks.install({str(trace_out)!r}, seed_offset={int(seed_offset)})\n"
        "del _edml_hooks\n"
        "_edml_sys.path[:] = _edml_path\n"
        "del _edml_sys, _edml_path\n"
    )


def kill_process_tree(root: psutil.Process) -> None:
    """Kill `root` and every descendant. Children first, so a parent cannot
    respawn them between the two steps.

    Takes a `psutil.Process`, not a bare pid: a pid can be recycled once its
    process exits, and the final cleanup runs after the kernel has already
    shut down. `is_running()` compares the creation time as well as the pid,
    so a recycled pid is someone else's process and is left alone.
    """
    try:
        if not root.is_running():
            return
        victims = [*root.children(recursive=True), root]
    except psutil.NoSuchProcess:
        return
    for process in victims:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
    psutil.wait_procs(victims, timeout=5)


def _kernel_pid(client: NotebookClient) -> int | None:
    manager = getattr(client, "km", None)
    provisioner = getattr(manager, "provisioner", None)
    process = getattr(provisioner, "process", None)
    pid = getattr(process, "pid", None)
    return int(pid) if pid else None


def _collect_stdout(cell: Any) -> str:
    chunks = [
        out.get("text", "") for out in cell.get("outputs", []) if out.get("output_type") == "stream"
    ]
    return "".join(chunks)


#: Run after the last cell. The capture used to be written only by `atexit` while the kernel
#: shut down, and jupyter_client kills a kernel that has not exited within a few seconds, so a
#: large capture was lost with no reason given (a real notebook, 2026-12-17).
_FINALIZE_SOURCE = "from app.audit.trace import hooks as _edml_hooks\n_edml_hooks.finalize()\n"


def _finalize_in_kernel(client: NotebookClient, nb: Any) -> None:
    cell = nbformat.v4.new_code_cell(_FINALIZE_SOURCE)
    cell.metadata["tags"] = [HIDDEN_CELL_TAG]
    nb.cells.append(cell)
    with contextlib.suppress(Exception):  # atexit remains the fallback
        client.execute_cell(cell, len(nb.cells) - 1)


def run_notebook(
    notebook: Path,
    trace_out: Path,
    *,
    cell_timeout: int = 600,
    total_timeout: int = 1800,
    seed_offset: int = 0,
    cwd: Path | None = None,
) -> NotebookRunResult:
    if sys.platform == "win32":
        # zmq needs a selector loop; the default Proactor loop works only via
        # a fallback thread and warns on every run. Set in the *parent* (the
        # CLI), never in the kernel.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    with warnings.catch_warnings():
        # Hand-written and older notebooks routinely lack cell ids. That is the
        # user's file and not ours to complain about.
        warnings.simplefilter("ignore")
        nb = nbformat.read(str(notebook), as_version=4)
    hidden = nbformat.v4.new_code_cell(_setup_cell_source(trace_out, seed_offset))
    hidden.metadata["tags"] = [HIDDEN_CELL_TAG]
    nb.cells.insert(0, hidden)

    client = NotebookClient(
        nb,
        timeout=cell_timeout,
        kernel_name="python3",
        allow_errors=False,
        resources={"metadata": {"path": str(cwd or notebook.parent)}},
    )
    result = NotebookRunResult(ok=False)
    watchdog_fired = threading.Event()
    kernel_proc: psutil.Process | None = None
    timer: threading.Timer | None = None

    def _on_budget_exhausted() -> None:
        watchdog_fired.set()
        if kernel_proc is not None:
            kill_process_tree(kernel_proc)

    try:
        with client.setup_kernel():
            pid = _kernel_pid(client)
            kernel_proc = psutil.Process(pid) if pid else None
            timer = threading.Timer(total_timeout, _on_budget_exhausted)
            timer.daemon = True
            timer.start()
            try:
                for index, cell in enumerate(nb.cells):
                    if cell.cell_type != "code":
                        continue
                    client.execute_cell(cell, index)
                    result.cells_run += 1
                    result.stdout += _collect_stdout(cell)
            except CellExecutionError:
                _finalize_in_kernel(client, nb)  # the kernel is alive: keep what was captured
                raise
            _finalize_in_kernel(client, nb)
        result.ok = True
    except CellTimeoutError:
        result.timed_out = True
        result.error = f"a cell exceeded {cell_timeout}s"
    except DeadKernelError:
        # The watchdog killing the kernel surfaces here, not as a timeout.
        result.timed_out = watchdog_fired.is_set()
        result.error = (
            f"the total budget of {total_timeout}s was exhausted"
            if result.timed_out
            else "the kernel died"
        )
    except CellExecutionError as exc:
        result.error = f"{exc.ename}: {exc.evalue}"
    finally:
        if timer is not None:
            timer.cancel()
        if kernel_proc is not None:
            kill_process_tree(kernel_proc)
    return result
