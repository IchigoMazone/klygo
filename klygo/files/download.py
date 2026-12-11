"""Unified file, directory, repository, and archive download helpers."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Optional

from klygo.utils.progress import ProgressBar
from klygo.validators import validate_type

from ._download import DownloadState, get_provider
from ._download._integrity import extract_archive_safely
from ._typing import PathInput
from .filesystem import copy, mkdir
from .paths import path as to_path

_VALID_MODES = {"auto", "direct", "archive"}


def _cache_entry_path(
    provider_name: str,
    source: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[PathInput] = None,
) -> Path:
    root = (
        to_path(cache_dir)
        if cache_dir is not None
        else (Path.home() / ".klygo" / "resources" / "downloads" / provider_name)
    )
    key = hashlib.sha256(f"{provider_name}|{source}|{revision or ''}".encode("utf-8")).hexdigest()[:24]
    return root / key


def download(
    source: PathInput,
    destination: Optional[PathInput] = None,
    overwrite: bool = False,
    verbose: bool = True,
    *,
    output_dir: Optional[PathInput] = None,
    backend: str = "auto",
    mode: str = "auto",
    recursive: bool = True,
    extract: bool = True,
    keep_archive: bool = False,
    resume: bool = True,
    workers: int = 4,
    timeout: float = 60.0,
    retries: int = 0,
    chunk_size: int = 1024 * 1024,
    headers: Optional[Dict[str, str]] = None,
    auth: Any = None,
    checksum: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    algorithm: str = "sha256",
    expected_size: Optional[int] = None,
    cache: bool = False,
    cache_dir: Optional[PathInput] = None,
    return_path: bool = False,
    **kwargs: Any,
) -> Optional[Path]:
    """Download a file, directory, archive, or repository from supported providers.

    Supports HTTP/HTTPS/FTP, Google Drive (public and authenticated API),
    GitHub repositories/subdirectories, Hugging Face Hub, and local/mounted
    filesystems.
    """
    validate_type(source, (str, os.PathLike), "source")
    validate_type(overwrite, bool, "overwrite")
    validate_type(verbose, bool, "verbose")
    validate_type(recursive, bool, "recursive")
    validate_type(extract, bool, "extract")
    validate_type(keep_archive, bool, "keep_archive")
    validate_type(resume, bool, "resume")
    validate_type(cache, bool, "cache")
    validate_type(return_path, bool, "return_path")

    if destination is not None and output_dir is not None:
        raise ValueError("Specify either 'destination' or 'output_dir', not both.")
    raw_dest = destination if destination is not None else (output_dir if output_dir is not None else ".")
    validate_type(raw_dest, (str, os.PathLike), "destination")

    if mode not in _VALID_MODES:
        raise ValueError(f"Unsupported download mode {mode!r}. Expected one of {sorted(_VALID_MODES)}.")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive number of seconds")
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError("retries must be a non-negative integer")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")

    if expected_sha256 is not None:
        if (
            not isinstance(expected_sha256, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256) is None
        ):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
        if checksum is None:
            checksum = expected_sha256
            algorithm = "sha256"

    source_text = os.fspath(source)
    destination_dir = to_path(raw_dest)
    mkdir(destination_dir, parents=True, exist_ok=True)

    state = DownloadState.RESOLVING
    provider = get_provider(source_text, backend=backend)
    resource = provider.resolve(source_text, **kwargs)

    allow_directory = (backend.lower() != "auto") or (mode != "auto")
    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "archive" if (provider.name == "github" and resource.resource_type == "repository") else "direct"

    if effective_mode == "archive" and "archive" not in provider.capabilities:
        raise ValueError(f"Provider {provider.name!r} does not support archive mode.")

    if cache and resource.resource_type == "file" and auth is None:
        cached_dir = _cache_entry_path(
            provider.name,
            source_text,
            revision=resource.revision,
            cache_dir=cache_dir,
        )
        if cached_dir.is_dir():
            cached_files = [p for p in cached_dir.iterdir() if p.is_file()]
            if len(cached_files) == 1:
                target = destination_dir / cached_files[0].name
                if not target.exists() or overwrite:
                    copy(cached_files[0], target, overwrite=overwrite)
                return target if return_path else None

    transfer_kwargs = {
        "recursive": recursive,
        "extract": extract,
        "keep_archive": keep_archive,
        "overwrite": overwrite,
        "resume": resume,
        "workers": workers,
        "timeout": float(timeout),
        "retries": retries,
        "chunk_size": chunk_size,
        "headers": headers,
        "auth": auth,
        "checksum": checksum,
        "algorithm": algorithm,
        "expected_size": expected_size,
        "verbose": verbose,
        "allow_directory": allow_directory,
        "sleep_fn": time.sleep,
        **kwargs,
    }

    def _run() -> Path:
        nonlocal state
        state = DownloadState.DOWNLOADING
        if effective_mode == "archive":
            result_path = provider.download_archive(resource, destination_dir, **transfer_kwargs)
        else:
            result_path = provider.download_file(resource, destination_dir, **transfer_kwargs)

        if extract and mode in ("auto", "archive") and result_path.is_file() and provider.name != "local":
            state = DownloadState.EXTRACTING
            result_path = extract_archive_safely(
                result_path,
                destination_dir,
                overwrite=overwrite,
                keep_archive=keep_archive,
            )

        if cache and result_path.is_file() and auth is None:
            cached_dir = _cache_entry_path(
                provider.name,
                source_text,
                revision=resource.revision,
                cache_dir=cache_dir,
            )
            mkdir(cached_dir, parents=True, exist_ok=True)
            copy(result_path, cached_dir / result_path.name, overwrite=True)

        state = DownloadState.COMPLETED
        return result_path

    with ProgressBar(total=1, desc=f"Downloading ({provider.name})", unit="task", verbose=verbose, colour="cyan") as bar:
        out_path = _run()
        bar.update(1)

    return out_path if return_path else None


__all__ = ["download"]
