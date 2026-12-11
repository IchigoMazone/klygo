"""Centralized format registry and capability lookup."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from ._base import FormatHandler
from ._structured import STRUCTURED_HANDLERS
from ._tabular_text import TABULAR_TEXT_HANDLERS

_BY_NAME: Dict[str, FormatHandler] = {}
_BY_TOKEN: Dict[str, FormatHandler] = {}

for _handler in (*STRUCTURED_HANDLERS, *TABULAR_TEXT_HANDLERS):
    _BY_NAME[_handler.name] = _handler
    _BY_TOKEN[_handler.name] = _handler
    for _ext in _handler.extensions:
        _BY_TOKEN[_ext.lstrip(".").lower()] = _handler
    for _alias in _handler.aliases:
        _BY_TOKEN[_alias.lstrip(".").lower()] = _handler


def normalize_format_token(fmt: str) -> str:
    """Normalize a format name or extension (case-insensitive, strip leading dot)."""
    if not isinstance(fmt, str) or not fmt.strip():
        raise ValueError("Format must be a non-empty string.")
    return fmt.strip().lstrip(".").lower()


def get_handler(fmt: str) -> FormatHandler:
    """Return the :class:`FormatHandler` for a format name, alias, or extension."""
    token = normalize_format_token(fmt)
    handler = _BY_TOKEN.get(token)
    if handler is None:
        supported = ", ".join(sorted(_BY_NAME))
        raise ValueError(f"Unsupported format {fmt!r}. Supported: {supported}")
    return handler


def resolve_path_handler(path: Path, fmt: Optional[str] = None) -> FormatHandler:
    """Resolve format handler from explicit ``fmt`` or path suffix."""
    if fmt is not None:
        return get_handler(fmt)
    suffix = path.suffix.lower()
    if not suffix and path.name.lower().startswith(".env"):
        suffix = ".env"
    if not suffix:
        raise ValueError(f"Cannot infer format from path without extension: {path}")
    return get_handler(suffix)


def formats() -> Dict[str, Dict[str, object]]:
    """Return inventory of all registered format families and capabilities."""
    return {
        name: {
            "extensions": list(handler.extensions),
            "aliases": list(handler.aliases),
            "binary": handler.binary,
            "capabilities": sorted(handler.capabilities),
        }
        for name, handler in _BY_NAME.items()
    }


def supports(format: str, operation: Optional[str] = None) -> bool:
    """Return whether ``format`` is supported (and optionally supports ``operation``)."""
    try:
        handler = get_handler(format)
    except ValueError:
        return False
    if operation is None:
        return True
    return str(operation).strip().lower() in handler.capabilities
