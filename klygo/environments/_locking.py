"""Interprocess file locking and environment usage leases."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Iterator, Optional

from ._security import LockTimeoutError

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
def file_lock(lock_path: Path, *, timeout: float = 30.0) -> Iterator[None]:
    """Acquire both an in-process RLock and an interprocess OS file lock."""
    resolved = lock_path.resolve()
    key = str(resolved)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tlock = _get_thread_lock(key)
    deadline = time.monotonic() + timeout
    if not tlock.acquire(timeout=timeout):
        raise LockTimeoutError(f"Timed out waiting for thread lock: {resolved}", code="LOCK_TIMEOUT")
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
                    raise LockTimeoutError(f"Timed out waiting for file lock: {resolved}", code="LOCK_TIMEOUT")
                time.sleep(0.05)
        yield
    finally:
        _THREAD_DEPTHS[key] = depth
        if fh is not None:
            _unlock_fh(fh)
            fh.close()
        tlock.release()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _lease_dir(locks_root: Path, env_name: str) -> Path:
    return locks_root / "leases" / env_name


def active_leases(locks_root: Path, env_name: str) -> list[dict[str, Any]]:
    """Return active non-stale leases for ``env_name``."""
    folder = _lease_dir(locks_root, env_name)
    if not folder.exists():
        return []
    host = socket.gethostname()
    active: list[dict[str, Any]] = []
    for entry in folder.glob("*.lease.json"):
        try:
            data = json.loads(entry.read_text(encoding="utf-8"))
        except Exception:
            continue
        pid = int(data.get("pid", 0))
        entry_host = data.get("host")
        if entry_host == host and not _pid_alive(pid):
            # Conservative stale cleanup only when same host confirms PID is gone.
            try:
                entry.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        active.append(data)
    return active


@contextmanager
def acquire_lease(locks_root: Path, env_name: str, *, exclusive_lock_path: Optional[Path] = None) -> Iterator[dict[str, Any]]:
    """Hold a shared read-lease for an environment across process usage."""
    folder = _lease_dir(locks_root, env_name)
    folder.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    pid = os.getpid()
    tid = threading.get_ident()
    token = f"{pid}-{tid}-{time.time_ns()}"
    lease_file = folder / f"{token}.lease.json"
    payload = {
        "env": env_name,
        "pid": pid,
        "tid": tid,
        "host": host,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    def _write_lease() -> None:
        tmp = folder / f".{token}.tmp"
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(lease_file)

    if exclusive_lock_path is not None:
        with file_lock(exclusive_lock_path, timeout=10.0):
            _write_lease()
    else:
        _write_lease()

    try:
        yield payload
    finally:
        try:
            lease_file.unlink(missing_ok=True)
        except OSError:
            pass
