"""File metadata, sizing, hashing, and comparison."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from typing import Any, Dict, Union

from klygo.utils.formatting import human_size as _human_size
from klygo.validators import validate_type

from ._typing import PathInput
from .filesystem import exists, find, is_dir, is_file
from .paths import extension, name, parent, path as _to_path, stem


def size(path: PathInput, human: bool = False) -> Union[int, str]:
    """Calculate the size of a file or directory tree.

    Directory sizes are the sum of all descendant regular files.

    Parameters
    ----------
    path : str or os.PathLike[str]
        Path to inspect or operate on.
    human : bool, default=False
        Return a human-readable size rather than an integer.

    Returns
    -------
    int or str
        Bytes, or a formatted size when ``human=True``.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.

    See Also
    --------
    info

    Examples
    --------
    >>> from klygo import files
    >>> files.size("model.onnx", human=True)
    """
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    total = (
        candidate.stat().st_size
        if is_file(candidate)
        else sum(item.stat().st_size for item in find(candidate, "*", recursive=True))
    )
    return _human_size(total) if human else total


def hash(path: PathInput, algorithm: str = "sha256", *, length: Optional[int] = None) -> str:
    """Calculate a streaming checksum for a file.

    Files are processed in chunks, so large files are not loaded fully into memory.

    Parameters
    ----------
    path : str or os.PathLike[str]
        Path to inspect or operate on.
    algorithm : str, default='sha256'
        Algorithm accepted by ``hashlib.new``.

    Returns
    -------
    str
        Lowercase hexadecimal checksum.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.
    ValueError
        If the path is not a file or the algorithm is unknown.

    See Also
    --------
    compare

    Examples
    --------
    >>> from klygo import files
    >>> digest = files.hash("model.onnx", "sha256")
    """
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    if not is_file(candidate):
        raise ValueError(f"Path must be a file to hash: {candidate}")
    hasher = hashlib.new(algorithm)
    with candidate.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            hasher.update(chunk)
    if algorithm.lower().startswith("shake_"):
        if length is None or length <= 0:
            raise ValueError(f"Algorithm {algorithm!r} requires a positive integer length.")
        return hasher.hexdigest(length)
    return hasher.hexdigest()


def info(path: PathInput) -> Dict[str, Any]:
    """Collect common metadata for a file or directory.

    The result includes names, type flags, byte and human sizes, and timestamps.
    Directory size requires traversal of its descendants.

    Parameters
    ----------
    path : str or os.PathLike[str]
        Path to inspect or operate on.

    Returns
    -------
    dict[str, Any]
        Filesystem metadata with stable keys.

    Raises
    ------
    FileNotFoundError
        If the path does not exist.

    See Also
    --------
    size
    hash

    Examples
    --------
    >>> from klygo import files, utils
    >>> metadata = files.info("model.onnx")
    >>> utils.tabulate(metadata, title="File information")
    """
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    stat = candidate.stat()
    byte_size = size(candidate)
    return {
        "name": name(candidate),
        "stem": stem(candidate),
        "extension": extension(candidate),
        "parent": parent(candidate),
        "size": byte_size,
        "human_size": _human_size(byte_size),
        "is_file": is_file(candidate),
        "is_dir": is_dir(candidate),
        "created": datetime.fromtimestamp(stat.st_ctime),
        "modified": datetime.fromtimestamp(stat.st_mtime),
    }


def compare(path1: PathInput, path2: PathInput, by: str = "content") -> bool:
    """Compare two files by checksum or binary content.

    A size check is performed first. Comparison then uses either checksums or chunked binary reads.

    Parameters
    ----------
    path1 : str or os.PathLike[str]
        Path to the first file.
    path2 : str or os.PathLike[str]
        Path to the second file.
    by : {'hash', 'content'}, default='content'
        File comparison strategy.

    Returns
    -------
    bool
        Whether both files contain identical bytes.

    Raises
    ------
    FileNotFoundError
        If either file does not exist.
    ValueError
        If ``by`` is not a supported strategy.

    See Also
    --------
    hash

    Examples
    --------
    >>> from klygo import files
    >>> files.compare("a.bin", "b.bin", by="content")
    """
    if by not in ("hash", "content"):
        raise ValueError(f"Invalid compare mode: {by!r}. Expected 'hash' or 'content'.")
    first = _to_path(path1)
    second = _to_path(path2)
    if not exists(first):
        raise FileNotFoundError(f"Path does not exist: {first}")
    if not exists(second):
        raise FileNotFoundError(f"Path does not exist: {second}")
    if first.stat().st_size != second.stat().st_size:
        return False
    if by == "hash":
        return hash(first) == hash(second)
    with first.open("rb") as left, second.open("rb") as right:
        while True:
            left_chunk = left.read(65536)
            right_chunk = right.read(65536)
            if left_chunk != right_chunk:
                return False
            if not left_chunk:
                return True


def disk_usage(path: PathInput = ".") -> dict[str, int]:
    """Return total, used, and free bytes for the filesystem containing ``path``."""
    import shutil

    candidate = _to_path(path)
    target = candidate if exists(candidate) else candidate.parent
    usage = shutil.disk_usage(target)
    return {"total": usage.total, "used": usage.used, "free": usage.free}


def mime_type(path: PathInput) -> Optional[str]:
    """Estimate the MIME type of ``path`` from its filename."""
    import mimetypes

    guessed, _encoding = mimetypes.guess_type(str(_to_path(path)))
    return guessed


def same_file(path1: PathInput, path2: PathInput) -> bool:
    """Return whether ``path1`` and ``path2`` refer to the same underlying file."""
    first = _to_path(path1)
    second = _to_path(path2)
    if not exists(first):
        raise FileNotFoundError(f"Path does not exist: {first}")
    if not exists(second):
        raise FileNotFoundError(f"Path does not exist: {second}")
    return os.path.samefile(first, second)


def is_readable(path: PathInput) -> bool:
    """Check advisory read access for ``path``."""
    candidate = _to_path(path)
    return exists(candidate) and os.access(candidate, os.R_OK)


def is_writable(path: PathInput) -> bool:
    """Check advisory write access for ``path``."""
    candidate = _to_path(path)
    return exists(candidate) and os.access(candidate, os.W_OK)


def is_executable(path: PathInput) -> bool:
    """Check advisory execute access for ``path``."""
    candidate = _to_path(path)
    return exists(candidate) and os.access(candidate, os.X_OK)


def verify_hash(
    path: PathInput,
    expected: str,
    algorithm: str = "sha256",
    *,
    length: Optional[int] = None,
) -> bool:
    """Return whether ``path`` matches the ``expected`` hex checksum."""
    actual = hash(path, algorithm=algorithm, length=length)
    return actual.lower() == str(expected).strip().lower()


def stat(path: PathInput, *, follow_symlinks: bool = True) -> os.stat_result:
    """Return the native ``os.stat_result`` for ``path``."""
    candidate = _to_path(path)
    if not exists(candidate) and follow_symlinks:
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    return candidate.stat() if follow_symlinks else candidate.lstat()


def owner(path: PathInput) -> Optional[str]:
    """Return the owner username of ``path``, or ``None`` when unsupported."""
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    try:
        return candidate.owner()
    except (NotImplementedError, KeyError, OSError):
        return None


def group(path: PathInput) -> Optional[str]:
    """Return the group name of ``path``, or ``None`` when unsupported."""
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    try:
        return candidate.group()
    except (NotImplementedError, KeyError, OSError):
        return None


def permissions(path: PathInput) -> str:
    """Return octal permission string (e.g. ``'0644'``) for ``path``."""
    import stat as _stat

    st = stat(path)
    return format(_stat.S_IMODE(st.st_mode), "04o")


__all__ = [
    "size", "hash", "info", "compare",
    "disk_usage", "mime_type", "same_file",
    "is_readable", "is_writable", "is_executable",
    "verify_hash", "stat", "owner", "group", "permissions",
]
