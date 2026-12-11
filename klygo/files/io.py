"""Structured-data loading, saving, streaming, validation, and conversion."""

from __future__ import annotations

import os
from typing import Any, Dict, Generator, Iterable, Optional

from klygo.utils.progress import ProgressBar
from klygo.validators import validate_type

from ._atomic import atomic_write_path
from ._formats import formats, get_handler, resolve_path_handler, supports
from ._typing import PathInput
from .filesystem import exists, is_file, is_symlink, mkdir, remove
from .paths import path as _to_path


def _run_with_progress(verbose: bool, description: str, function):
    with ProgressBar(total=1, desc=description, unit="file", verbose=verbose, colour="cyan") as progress:
        result = function()
        progress.update(1)
        return result


def _prepare_write_target(candidate, overwrite: bool, label: str) -> None:
    if is_symlink(candidate):
        if not overwrite:
            raise FileExistsError(f"Destination exists: {candidate}. Pass overwrite=True to replace.")
        remove(candidate, recursive=False)
    elif exists(candidate):
        if not is_file(candidate):
            raise ValueError(f"Destination must be a file, not a directory: {candidate}")
        if not overwrite:
            raise FileExistsError(f"Destination exists: {candidate}. Pass overwrite=True to replace.")
    if candidate.parent:
        mkdir(candidate.parent, parents=True, exist_ok=True)


def load(
    path: PathInput,
    as_lines: bool = False,
    verbose: bool = True,
    *,
    format: Optional[str] = None,
    native: bool = False,
    **kwargs: Any,
) -> Any:
    """Load structured data from a file using its extension or explicit ``format``."""
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    if not is_file(candidate):
        raise ValueError(f"Path must be a file: {candidate}")
    handler = resolve_path_handler(candidate, format)
    if handler.load_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support load().")

    call_kwargs = dict(kwargs)
    if handler.name == "text":
        call_kwargs["as_lines"] = as_lines
    if "native" in handler.capabilities:
        call_kwargs["native"] = native

    return _run_with_progress(
        verbose,
        f"Reading {handler.name.upper()}",
        lambda: handler.load_fn(candidate, **call_kwargs),
    )


def loads(
    data: str | bytes,
    format: str = "json",
    *,
    native: bool = False,
    **kwargs: Any,
) -> Any:
    """Deserialize structured data from an in-memory string or bytes payload."""
    handler = get_handler(format)
    if handler.loads_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support loads().")
    call_kwargs = dict(kwargs)
    if "native" in handler.capabilities:
        call_kwargs["native"] = native
    return handler.loads_fn(data, **call_kwargs)


def save(
    path: PathInput,
    data: Any,
    overwrite: bool = False,
    verbose: bool = True,
    indent: int = 4,
    fieldnames: Optional[list[str]] = None,
    *,
    atomic: bool = True,
    format: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Write structured data to a file with optional atomic staging."""
    validate_type(overwrite, bool, "overwrite")
    validate_type(verbose, bool, "verbose")
    validate_type(atomic, bool, "atomic")
    candidate = _to_path(path)
    handler = resolve_path_handler(candidate, format)
    if handler.save_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support save().")

    _prepare_write_target(candidate, overwrite, "save")
    call_kwargs = dict(kwargs)
    if handler.name in ("json", "yaml"):
        call_kwargs.setdefault("indent", indent)
    if handler.name == "csv" and fieldnames is not None:
        call_kwargs["fieldnames"] = fieldnames

    def _write() -> None:
        with atomic_write_path(
            candidate,
            atomic=atomic,
            overwrite=overwrite,
            replace_fn=os.replace,
            link_fn=os.link,
        ) as target_path:
            if isinstance(data, str) and not handler.binary:
                encoding = call_kwargs.get("encoding", "utf-8")
                errors = call_kwargs.get("errors", "strict")
                target_path.write_text(data, encoding=encoding, errors=errors)
            else:
                handler.save_fn(target_path, data, **call_kwargs)

    _run_with_progress(verbose, f"Writing {handler.name.upper()}", _write)


def dumps(data: Any, format: str = "json", **kwargs: Any) -> str | bytes:
    """Serialize an object to an in-memory string (or ``bytes`` for Pickle)."""
    handler = get_handler(format)
    if handler.dumps_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support dumps().")
    return handler.dumps_fn(data, **kwargs)


def iter_load(
    path: PathInput,
    *,
    format: Optional[str] = None,
    **kwargs: Any,
) -> Generator[Any, None, None]:
    """Stream records, rows, documents, lines, or XML elements lazily from a file."""
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    if not is_file(candidate):
        raise ValueError(f"Path must be a file: {candidate}")
    handler = resolve_path_handler(candidate, format)
    if handler.iter_load_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support iter_load().")
    return handler.iter_load_fn(candidate, **kwargs)


def iter_loads(
    data: str | bytes,
    format: str = "jsonl",
    **kwargs: Any,
) -> Generator[Any, None, None]:
    """Stream decoded records/documents/lines from an in-memory payload."""
    handler = get_handler(format)
    if handler.iter_loads_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support iter_loads().")
    return handler.iter_loads_fn(data, **kwargs)


def iter_save(
    path: PathInput,
    data: Iterable[Any],
    *,
    overwrite: bool = False,
    atomic: bool = True,
    format: Optional[str] = None,
    verbose: bool = False,
    **kwargs: Any,
) -> None:
    """Stream records/documents/lines into a file without collecting generators."""
    validate_type(overwrite, bool, "overwrite")
    validate_type(atomic, bool, "atomic")
    candidate = _to_path(path)
    handler = resolve_path_handler(candidate, format)
    if handler.iter_save_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support iter_save().")
    _prepare_write_target(candidate, overwrite, "iter_save")

    def _write() -> None:
        with atomic_write_path(candidate, atomic=atomic) as target_path:
            handler.iter_save_fn(target_path, data, **kwargs)

    _run_with_progress(verbose, f"Streaming {handler.name.upper()}", _write)


def iter_dumps(
    data: Any,
    format: str = "jsonl",
    **kwargs: Any,
) -> Generator[str, None, None]:
    """Yield encoded chunks/records/documents lazily from an in-memory source."""
    handler = get_handler(format)
    if handler.iter_dumps_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support iter_dumps().")
    return handler.iter_dumps_fn(data, **kwargs)


def append(
    path: PathInput,
    data: Any,
    *,
    format: Optional[str] = None,
    **kwargs: Any,
) -> None:
    """Append records, rows, YAML documents, or text lines to an existing or new file."""
    candidate = _to_path(path)
    handler = resolve_path_handler(candidate, format)
    if handler.append_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support append().")
    if candidate.parent:
        mkdir(candidate.parent, parents=True, exist_ok=True)
    handler.append_fn(candidate, data, **kwargs)


def convert(
    source: PathInput,
    target: PathInput,
    overwrite: bool = False,
    verbose: bool = True,
    *,
    source_format: Optional[str] = None,
    target_format: Optional[str] = None,
    source_options: Optional[Dict[str, Any]] = None,
    target_options: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> None:
    """Convert a structured-data file from one format to another."""
    src_opts = dict(source_options or {})
    tgt_opts = dict(target_options or {})
    tgt_opts.update(kwargs)
    data = load(source, verbose=verbose, format=source_format, **src_opts)
    save(target, data, overwrite=overwrite, verbose=verbose, format=target_format, **tgt_opts)


def converts(
    data: str | bytes,
    source_format: str,
    target_format: str,
    *,
    source_options: Optional[Dict[str, Any]] = None,
    target_options: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> str | bytes:
    """Convert an in-memory payload from ``source_format`` to ``target_format``."""
    src_opts = dict(source_options or {})
    tgt_opts = dict(target_options or {})
    tgt_opts.update(kwargs)
    decoded = loads(data, format=source_format, **src_opts)
    return dumps(decoded, format=target_format, **tgt_opts)


def validate(
    path: PathInput,
    *,
    format: Optional[str] = None,
    **kwargs: Any,
) -> bool:
    """Validate file syntax according to its inferred or explicit format."""
    candidate = _to_path(path)
    if not exists(candidate):
        raise FileNotFoundError(f"Path does not exist: {candidate}")
    if not is_file(candidate):
        raise ValueError(f"Path must be a file: {candidate}")
    handler = resolve_path_handler(candidate, format)
    if handler.validate_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support syntax validation.")
    return bool(handler.validate_fn(candidate, **kwargs))


def validates(
    data: str | bytes,
    format: str = "json",
    **kwargs: Any,
) -> bool:
    """Validate in-memory payload syntax for ``format``."""
    handler = get_handler(format)
    if handler.validates_fn is None:
        raise ValueError(f"Format {handler.name!r} does not support syntax validation.")
    return bool(handler.validates_fn(data, **kwargs))


__all__ = [
    "load",
    "save",
    "convert",
    "iter_load",
    "loads",
    "dumps",
    "converts",
    "append",
    "iter_save",
    "iter_loads",
    "iter_dumps",
    "validate",
    "validates",
    "formats",
    "supports",
]
