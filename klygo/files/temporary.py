"""Temporary file and directory helpers."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Optional

from ._typing import PathInput


def temp_file(
    *,
    mode: str = "w+b",
    suffix: Optional[str] = None,
    prefix: Optional[str] = None,
    dir: Optional[PathInput] = None,
    delete: bool = True,
    encoding: Optional[str] = None,
) -> Any:
    """Create and return a :class:`tempfile.NamedTemporaryFile` handle."""
    dir_str = str(dir) if dir is not None else None
    return tempfile.NamedTemporaryFile(
        mode=mode,
        suffix=suffix,
        prefix=prefix,
        dir=dir_str,
        delete=delete,
        encoding=encoding,
    )


def temp_dir(
    *,
    suffix: Optional[str] = None,
    prefix: Optional[str] = None,
    dir: Optional[PathInput] = None,
) -> tempfile.TemporaryDirectory[str]:
    """Create and return a :class:`tempfile.TemporaryDirectory` context manager."""
    dir_str = str(dir) if dir is not None else None
    return tempfile.TemporaryDirectory(suffix=suffix, prefix=prefix, dir=dir_str)


def temp_path(
    *,
    directory: bool = False,
    suffix: Optional[str] = None,
    prefix: Optional[str] = None,
    dir: Optional[PathInput] = None,
) -> Path:
    """Securely reserve a temporary file or directory path and return it."""
    dir_str = str(dir) if dir is not None else None
    if directory:
        return Path(tempfile.mkdtemp(suffix=suffix, prefix=prefix, dir=dir_str))
    fd, path_str = tempfile.mkstemp(suffix=suffix, prefix=prefix, dir=dir_str)
    os.close(fd)
    return Path(path_str)


def temp_root() -> Path:
    """Return the system temporary root directory."""
    return Path(tempfile.gettempdir())


__all__ = ["temp_file", "temp_dir", "temp_path", "temp_root"]
