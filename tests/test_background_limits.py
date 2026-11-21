"""Background work is slow and gentle: a few one-thread, below-normal-priority processes."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from app.runtime.background_limits import (
    BACKGROUND_CPU_PERCENT,
    BACKGROUND_MAX_WORKERS,
    background_worker_cap,
)


@pytest.mark.parametrize("cpus", [None, 1, 2, 3, 4, 16, 64])
def test_background_workers_stay_below_the_cpu_ceiling(cpus: int | None) -> None:
    assert background_worker_cap(cpus) == BACKGROUND_MAX_WORKERS == 1
    assert BACKGROUND_CPU_PERCENT == 60


def test_a_limited_process_gets_one_thread_and_below_normal_priority() -> None:
    """Run in a child so this test process keeps its own priority and threads."""
    script = textwrap.dedent("""
        import os, sys
        from app.runtime.background_limits import apply_background_limits
        applied = apply_background_limits()
        import pyarrow
        print(os.environ["OMP_NUM_THREADS"], pyarrow.cpu_count(), pyarrow.io_thread_count())
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = wintypes.HANDLE
            k.GetPriorityClass.argtypes = (wintypes.HANDLE,)
            k.GetPriorityClass.restype = wintypes.DWORD
            print(hex(k.GetPriorityClass(k.GetCurrentProcess())))
        else:
            print(os.nice(0))
        print(applied)
    """)
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True,
                         timeout=120).stdout.splitlines()
    assert out[0] == "1 1 1"
    if sys.platform == "win32":
        assert out[1] == "0x4000"            # BELOW_NORMAL_PRIORITY_CLASS
    else:
        assert int(out[1]) >= 10
    assert "below-normal priority" in out[2]


def test_research_and_rebuild_workers_start_with_the_limits() -> None:
    import inspect

    from app.research import build_orchestrator, research_service

    assert "supervised_call(" in inspect.getsource(research_service.ResearchService._run_admitted_batch)
    assert "initializer=research_worker_initializer" in inspect.getsource(build_orchestrator.schedule_pending_builds)


def _process_is_running(pid: int) -> bool:
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259   # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def test_a_worker_ends_when_the_process_that_started_it_is_killed(tmp_path) -> None:  # noqa: ANN001
    """A killed runner must not leave idle workers behind (five were found on 2026-11-14)."""
    import signal
    import time

    script = tmp_path / "runner.py"
    script.write_text(textwrap.dedent("""
        import os, time
        from concurrent.futures import ProcessPoolExecutor
        from app.runtime.background_limits import research_worker_initializer

        if __name__ == "__main__":
            with ProcessPoolExecutor(max_workers=1, initializer=research_worker_initializer) as pool:
                print(os.getpid(), pool.submit(os.getpid).result(), flush=True)
                time.sleep(300)
    """), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.getcwd())
    runner = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, env=env)
    worker_pid = 0
    try:
        assert runner.stdout is not None
        runner_pid, worker_pid = (int(part) for part in runner.stdout.readline().split())
        assert _process_is_running(worker_pid)

        os.kill(runner_pid, signal.SIGTERM)        # the interpreter itself (a venv launcher may sit above it)
        deadline = time.time() + 30
        while _process_is_running(worker_pid) and time.time() < deadline:
            time.sleep(0.2)
        assert not _process_is_running(worker_pid)
    finally:
        runner.kill()
        if worker_pid and _process_is_running(worker_pid):
            os.kill(worker_pid, signal.SIGTERM)


def test_the_import_pipelines_workers_start_with_the_limits_and_end_with_their_parent() -> None:
    import inspect

    from app.research import import_pipeline
    from app.runtime import background_limits

    from app.runtime import offline_supervisor
    assert "supervised_call(" in inspect.getsource(import_pipeline._run_replay_step)
    assert "research_worker_initializer()" in inspect.getsource(offline_supervisor._worker)
    assert "exit_with_parent()" in inspect.getsource(background_limits.research_worker_initializer)
