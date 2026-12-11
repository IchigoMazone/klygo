"""Base handler interface for structured data formats."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, FrozenSet, Tuple


@dataclass(frozen=True)
class FormatHandler:
    """Declarative format specification and codec dispatch table."""

    name: str
    extensions: Tuple[str, ...]
    aliases: Tuple[str, ...] = ()
    binary: bool = False
    capabilities: FrozenSet[str] = field(default_factory=frozenset)
    load_fn: Callable[..., Any] | None = None
    save_fn: Callable[..., None] | None = None
    loads_fn: Callable[..., Any] | None = None
    dumps_fn: Callable[..., Any] | None = None
    iter_load_fn: Callable[..., Any] | None = None
    iter_save_fn: Callable[..., None] | None = None
    iter_loads_fn: Callable[..., Any] | None = None
    iter_dumps_fn: Callable[..., Any] | None = None
    append_fn: Callable[..., None] | None = None
    validate_fn: Callable[..., bool] | None = None
    validates_fn: Callable[..., bool] | None = None
