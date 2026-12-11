"""Thread-safe and process-safe artifact caching locks."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from klygo import files
from klygo.environments._locking import file_lock


def lock_path_for(resource: object) -> str:
    """Return the companion lockfile path for a target file or directory."""
    resolved = files.resolve(resource)
    return str(files.join(files.parent(resolved), f".{files.name(resolved)}.lock"))


@contextmanager
def cache_lock(resource: object) -> Iterator[None]:
    """Serialize concurrent thread and process mutations on ``resource``."""
    lock_file_path = lock_path_for(resource)
    with file_lock(files.path(lock_file_path)):
        yield
