"""Keep heavy offline work slow and gentle so it can never overload the PC.

On 2026-11-09 the PC powered off hard (Kernel-Power 41, no bug check) while research used one
worker process per logical CPU (15 of 16) to rebuild every session, beside a training run and a
Databento import: hours of full load. Offline work (research rebuilds, training, imports) has no
deadline, so it now runs with a small fixed number of worker processes, each with one compute
thread, at below-normal priority: the desktop and the live recording always come first, and the
CPU stays far from full load. It takes longer; it gives the same results.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import time

# At most ten one-thread research processes.  On the target 16-logical-CPU PC
# this is about 63%, raised on the user's request 2026-11-14 for speed.  Lower it first if the PC shuts down under load.
BACKGROUND_MAX_WORKERS = 10
BACKGROUND_CPU_PERCENT = 70
# Compute threads per background process (numeric libraries and Arrow would otherwise start one
# per logical CPU in EVERY process).
BACKGROUND_THREADS = 1
_THREAD_VARIABLES = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)
_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000   # Windows SetPriorityClass


def background_worker_cap(cpu_count: int | None) -> int:
    """Return a worker cap that can never exceed ``BACKGROUND_CPU_PERCENT`` of logical CPUs."""
    cpus = max(1, int(cpu_count or 1))
    percent_cap = max(1, cpus * BACKGROUND_CPU_PERCENT // 100)
    return min(BACKGROUND_MAX_WORKERS, percent_cap)


def apply_background_limits(threads: int = BACKGROUND_THREADS, *, lower_priority: bool = True) -> list[str]:
    """Limit THIS process: ``threads`` compute threads and below-normal priority. Returns what it set.

    Call it first thing in a background process (a research worker, a training run, an import
    tool), never in the recording backend itself. Every step is best effort: a library that is not
    installed, or a platform call that is refused, leaves the rest in place.
    """
    threads = min(max(1, int(threads)), background_worker_cap(os.cpu_count()))
    applied: list[str] = []
    for name in _THREAD_VARIABLES:        # libraries loaded after this read them at start-up
        os.environ[name] = str(threads)
    applied.append(f"{threads} compute thread(s)")
    try:                                  # libraries already loaded: limit their pools now
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=threads)
    except Exception:  # noqa: BLE001 - optional
        pass
    try:
        import pyarrow

        pyarrow.set_cpu_count(threads)
        pyarrow.set_io_thread_count(max(1, threads))
        applied.append(f"Arrow {threads} thread(s)")
    except Exception:  # noqa: BLE001 - optional
        pass
    if lower_priority and _lower_priority():
        applied.append("below-normal priority")
    return applied


def _lower_priority() -> bool:
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE   # 64-bit pseudo-handle, never truncated
            kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.SetPriorityClass.restype = wintypes.BOOL
            return bool(kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), _BELOW_NORMAL_PRIORITY_CLASS))
        os.nice(10)
        return True
    except Exception:  # noqa: BLE001 - best effort
        return False


# A replay creates and drops millions of small objects that never form reference cycles, while
# the default settings look for cycles every couple of thousand allocations, re-walking a heap
# that holds a whole day's decisions. Looking a hundred times less often measured 7-9% faster on a
# real day and changes no result; cycles are still collected.
_WORKER_GC_THRESHOLDS = (200_000, 50, 100)


def research_worker_initializer() -> None:
    """``ProcessPoolExecutor(initializer=...)`` for background research workers."""
    apply_background_limits()
    exit_with_parent()
    gc.set_threshold(*_WORKER_GC_THRESHOLDS)



def exit_with_parent() -> None:
    """End THIS worker process when the process that started it ends.

    A pool's workers are told to stop when their parent exits normally, but a parent that is
    killed (or crashes) leaves them alive and idle, holding memory, for as long as the PC stays
    on; on 2026-11-14 five such workers were found beside a restarted pipeline. A worker only
    computes and writes its results through atomic replaces, so ending it at any moment is safe.
    """
    parent = os.getppid()
    threading.Thread(target=_wait_for_parent_exit, args=(parent,), name="exit-with-parent", daemon=True).start()


_SYNCHRONIZE = 0x00100000
_INFINITE = 0xFFFFFFFF


def _wait_for_parent_exit(parent_pid: int) -> None:
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
            kernel32.WaitForSingleObject.restype = wintypes.DWORD
            handle = kernel32.OpenProcess(_SYNCHRONIZE, False, parent_pid)
            if not handle:
                return                      # the parent cannot be watched: keep working
            if kernel32.WaitForSingleObject(handle, _INFINITE) != 0:
                return                      # the wait failed, which says nothing about the parent
        else:
            while os.getppid() == parent_pid:
                time.sleep(2.0)
    except Exception:  # noqa: BLE001 - best effort
        return
    os._exit(1)
