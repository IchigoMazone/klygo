"""Per-resource cache initialization locks, shared by threads and processes."""

from contextlib import contextmanager
import errno
import os
import threading
import time
from weakref import WeakValueDictionary

from klygo import files

if os.name == "nt":
    import msvcrt
else:
    import fcntl

_LOCKS = WeakValueDictionary()
_LOCKS_GUARD = threading.Lock()


@contextmanager
def cache_lock(resource):
    """Lock one cache entry; never hold this lock during model inference."""
    resource = files.resolve(resource)
    key = str(resource)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
    with lock:
        files.mkdir(resource.parent)
        path = resource.parent / f".{resource.name}.lock"
        # The lock file remains in place so contenders always lock the same inode.
        with path.open("a+b") as stream:
            if os.name == "nt":
                stream.seek(0, 2)
                if stream.tell() == 0:
                    stream.write(b"\0")
                    stream.flush()
                stream.seek(0)
                while True:
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as error:
                        if error.errno not in {
                            errno.EACCES,
                            errno.EAGAIN,
                            errno.EDEADLK,
                        }:
                            raise
                        time.sleep(0.05)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
