"""One OS-owned slot for offline computation across every data root in this installation."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

_held = threading.local()


def runtime_root() -> Path:
    """Return the installation runtime directory, independent of CWD and input folder."""
    return Path(os.environ.get("MNQ_OFFLINE_RUNTIME_DIR", Path(__file__).resolve().parents[2] / "runtime")).resolve()


def owns_heavy_work() -> bool:
    """Whether the current thread holds the installation slot."""
    return getattr(_held, "owner", None) == (os.getpid(), runtime_root() / "offline-work.lock")


@contextmanager
def supervised_lease(admitted: bool) -> Iterator[None]:
    """Reuse the supervising parent's lease in its single synchronous compute child."""
    if not admitted:
        yield
        return
    _held.owner = (os.getpid(), runtime_root() / "offline-work.lock")
    try:
        yield
    finally:
        del _held.owner


@contextmanager
def exclusive_file(path: Path) -> Iterator[bool]:
    """Try an exclusive OS file lock; process exit or closing the handle releases it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.fstat(handle.fileno()).st_size == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            import errno

            if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            yield False
            return
        yield True


@contextmanager
def heavy_work(
    raw_root: Path, *, wait: bool = True, cancelled: Callable[[], bool] | None = None,
    on_wait: Callable[[], None] | None = None,
) -> Iterator[bool]:
    """Acquire the installation slot before working. Nested calls on its owning thread reuse it.

    The recording root identifies the job, never the lock. A custom data folder on another
    drive must still share a slot with an import into the default folder.
    """
    path = runtime_root() / "offline-work.lock"
    owner = (os.getpid(), path)
    if getattr(_held, "owner", None) == owner:
        yield True
        return
    while True:
        with exclusive_file(path) as acquired:
            if acquired:
                _held.owner = owner
                try:
                    yield True
                finally:
                    del _held.owner
                return
        if not wait or (cancelled is not None and cancelled()):
            yield False
            return
        if on_wait:
            on_wait()
            on_wait = None
        time.sleep(0.25)
