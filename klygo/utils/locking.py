"""In-process and interprocess file locking utilities."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Iterator, Optional

_THREAD_LOCKS: dict[str, threading.RLock] = {}
_THREAD_DEPTHS: dict[str, int] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _get_thread_lock(key: str) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[key] = lock
            _THREAD_DEPTHS[key] = 0
        return lock


def _try_flock(fh: Any) -> bool:
    if sys.platform == "win32":
        import msvcrt

        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False


def _unlock_fh(fh: Any) -> None:
    if sys.platform == "win32":
        import msvcrt

        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass


@contextmanager
def file_lock(
    lock_path: Path,
    *,
    timeout: float = 30.0,
    on_timeout: Optional[Callable[[str], Exception]] = None,
) -> Iterator[None]:
    """Acquire both an in-process RLock and an interprocess OS file lock."""
    resolved = lock_path.resolve()
    key = str(resolved)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock(key)
    deadline = time.monotonic() + timeout
    timeout_factory = on_timeout or TimeoutError
    if not tlock.acquire(timeout=timeout):
        raise timeout_factory(f"Timed out waiting for thread lock: {resolved}")
    fh = None
    depth = _THREAD_DEPTHS.get(key, 0)
    _THREAD_DEPTHS[key] = depth + 1
    try:
        if depth == 0:
            fh = resolved.open("a+b")
            if resolved.stat().st_size == 0:
                fh.write(b"\0")
                fh.flush()
            while not _try_flock(fh):
                if time.monotonic() >= deadline:
                    raise timeout_factory(f"Timed out waiting for file lock: {resolved}")
                time.sleep(0.05)
        yield
    finally:
        _THREAD_DEPTHS[key] = depth
        if fh is not None:
            _unlock_fh(fh)
            fh.close()
        tlock.release()
