"""Stream and binary I/O helpers."""

from __future__ import annotations

import builtins as _builtins
import io
import tempfile
from typing import Any, Optional, Union

from ._typing import PathInput
from .filesystem import mkdir
from .paths import path as _to_path


def memory_stream(initial: Optional[Union[str, bytes]] = None) -> Union[io.StringIO, io.BytesIO]:
    """Return an in-memory text or binary stream."""
    if initial is None or isinstance(initial, str):
        return io.StringIO(initial or "")
    if isinstance(initial, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(initial))
    raise TypeError("initial must be str, bytes-like, or None")


def spooled_file(
    max_size: int = 1024 * 1024,
    *,
    mode: str = "w+b",
    encoding: Optional[str] = None,
) -> tempfile.SpooledTemporaryFile[Any]:
    """Return a :class:`tempfile.SpooledTemporaryFile` spilling to disk above ``max_size``."""
    return tempfile.SpooledTemporaryFile(max_size=max_size, mode=mode, encoding=encoding)


def open_file(
    path: PathInput,
    mode: str = "r",
    *,
    buffering: int = -1,
    encoding: Optional[str] = None,
    errors: Optional[str] = None,
    newline: Optional[str] = None,
) -> Any:
    """Open a file using built-in ``open`` with UTF-8 default for text modes."""
    candidate = _to_path(path)
    if any(flag in mode for flag in ("w", "a", "x", "+")) and candidate.parent:
        mkdir(candidate.parent, parents=True, exist_ok=True)
    if "b" not in mode and encoding is None:
        encoding = "utf-8"
    return _builtins.open(
        candidate,
        mode=mode,
        buffering=buffering,
        encoding=encoding,
        errors=errors,
        newline=newline,
    )


def read_bytes(path: PathInput) -> bytes:
    """Read the full binary contents of ``path``."""
    return _to_path(path).read_bytes()


def write_bytes(
    path: PathInput,
    data: Union[bytes, bytearray, memoryview],
    *,
    overwrite: bool = False,
) -> int:
    """Write binary ``data`` to ``path``, returning bytes written."""
    candidate = _to_path(path)
    if candidate.exists() and not overwrite:
        raise FileExistsError(f"Destination exists: {candidate}. Pass overwrite=True to replace.")
    if candidate.parent:
        mkdir(candidate.parent, parents=True, exist_ok=True)
    return candidate.write_bytes(bytes(data))


def append_bytes(path: PathInput, data: Union[bytes, bytearray, memoryview]) -> int:
    """Append binary ``data`` to ``path``, returning bytes written."""
    candidate = _to_path(path)
    if candidate.parent:
        mkdir(candidate.parent, parents=True, exist_ok=True)
    with _builtins.open(candidate, "ab") as stream:
        return stream.write(bytes(data))


__all__ = [
    "memory_stream",
    "spooled_file",
    "open_file",
    "read_bytes",
    "write_bytes",
    "append_bytes",
]
