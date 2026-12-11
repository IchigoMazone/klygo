"""Backward-compatible shim for ``klygo.environments._cli``."""

from klygo.cli.env import NATIVE_GROUPS, _build_env_parser, _handle_cache, _handle_native, handle_env
from klygo.cli.main import main

__all__ = [
    "NATIVE_GROUPS",
    "_build_env_parser",
    "_handle_cache",
    "_handle_native",
    "handle_env",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
