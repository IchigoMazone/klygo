"""Integrity verification, safe path containment, and archive extraction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from klygo import archive
from klygo.files.metadata import hash as file_hash


def verify_downloaded_file(
    path: Path,
    *,
    expected_size: Optional[int] = None,
    checksum: Optional[str] = None,
    algorithm: str = "sha256",
) -> None:
    """Validate byte length and checksum of a downloaded file before publishing."""
    if not path.is_file():
        raise OSError(f"Downloaded file is missing: {path}")
    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise OSError(
            f"Incomplete transfer for {path.name}: expected {expected_size} bytes, got {actual_size}."
        )
    if checksum is not None:
        digest = file_hash(path, algorithm=algorithm)
        if digest.lower() != checksum.strip().lower():
            label = "expected_sha256 / sha256" if algorithm.lower() == "sha256" else algorithm
            raise ValueError(
                f"Checksum mismatch ({label}) for {path.name}: expected {checksum}, got {digest}."
            )


def safe_relative_destination(base_dir: Path, relative_path: str) -> Path:
    """Resolve ``relative_path`` safely inside ``base_dir``, preventing traversal."""
    cleaned = relative_path.replace("\\", "/").lstrip("/")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid relative path: {relative_path!r}")
    candidate = (base_dir / cleaned).resolve(strict=False)
    base_resolved = base_dir.resolve(strict=False)
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal blocked for entry: {relative_path!r}") from exc
    return candidate


def extract_archive_safely(
    archive_path: Path,
    target_dir: Path,
    *,
    overwrite: bool = False,
    keep_archive: bool = False,
) -> Path:
    """Extract a supported archive using ``klygo.archive`` and clean up on success."""
    if not archive.is_archive(archive_path):
        return archive_path
    target_dir.mkdir(parents=True, exist_ok=True)
    archive.extract(archive_path, target_dir, overwrite=overwrite, verbose=False)
    if not keep_archive and archive_path.is_file():
        os.unlink(archive_path)
    return target_dir
