"""Atomic file write helpers for ``klygo.files``."""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def atomic_write_path(
    target: Path,
    *,
    atomic: bool = True,
    overwrite: bool = True,
    replace_fn=os.replace,
    link_fn=os.link,
) -> Iterator[Path]:
    """Yield a temporary staging path when ``atomic=True`` and publish on success."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not atomic:
        yield target
        return

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        yield temp_path
        if overwrite:
            replace_fn(temp_path, target)
        else:
            link_fn(temp_path, target)
            temp_path.unlink(missing_ok=True)
    except Exception:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise
