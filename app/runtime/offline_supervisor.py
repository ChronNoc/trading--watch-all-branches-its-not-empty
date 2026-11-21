"""Run a background operation in one disposable, low-priority process."""

from __future__ import annotations

import multiprocessing as mp
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any, TypeVar

from app.runtime.background_limits import research_worker_initializer
from app.runtime.heavy_work import owns_heavy_work, supervised_lease

_T = TypeVar("_T")
_channel: Connection | None = None
_last_sent = 0.0
STALL_SECONDS = 45 * 60


class WorkerStalled(TimeoutError):
    """The owned worker was terminated after its work stopped advancing."""


def work_advanced(*, force: bool = False) -> None:
    """Signal an actual batch, stage change, or committed artifact to the supervisor."""
    global _last_sent
    if _channel is None:
        return
    now = time.monotonic()
    if force or now - _last_sent >= 5:
        _channel.send(("progress", None))
        _last_sent = now


def _worker(channel: Connection, fn: Callable[..., Any], args: tuple[Any, ...], admitted: bool) -> None:
    global _channel
    _channel = channel
    try:
        research_worker_initializer()
        work_advanced(force=True)
        with supervised_lease(admitted):
            channel.send(("done", fn(*args)))
    except BaseException as error:
        channel.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        channel.close()


def supervised_call(
    fn: Callable[..., _T], *args: Any, stall_seconds: float = STALL_SECONDS,
    on_tick: Callable[[], None] | None = None,
) -> _T:
    """Run a spawn-safe function; a stalled worker is joined before control returns."""
    context = mp.get_context("spawn")
    rx, tx = context.Pipe(duplex=False)
    child = context.Process(target=_worker, args=(tx, fn, args, owns_heavy_work()))
    try:
        child.start()
        tx.close()
        # Windows spawn imports the numerical libraries before the child can acknowledge startup.
        deadline = time.monotonic() + max(60.0, stall_seconds)
        next_tick = time.monotonic() + 10.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise WorkerStalled(f"no work advanced for {stall_seconds:g} seconds")
            if rx.poll(min(10.0, remaining)):
                try:
                    event, value = rx.recv()
                except EOFError as error:
                    raise RuntimeError("offline worker exited without publishing its result") from error
                if event == "done":
                    return value
                if event == "error":
                    raise RuntimeError(value)
                deadline = time.monotonic() + stall_seconds
            if on_tick and time.monotonic() >= next_tick:
                on_tick()
                next_tick = time.monotonic() + 10.0
    finally:
        rx.close()
        tx.close()
        if child.pid is not None:
            child.join(0.5)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()
