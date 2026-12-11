"""Top-level command-line router for ``klygo``."""

from __future__ import annotations

import sys
from typing import Callable, Dict, Optional, Sequence

from .env import handle_env
from .files import handle_files
from .models import handle_models

_SUBCOMMANDS: Dict[str, Callable[[Sequence[str]], int]] = {
    "env": handle_env,
    "files": handle_files,
    "models": handle_models,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``klygo`` CLI."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in {"-h", "--help"}:
        groups = "|".join(sorted(_SUBCOMMANDS))
        print(f"Usage: klygo <{groups}> <command> [args...]")
        return 0

    group = args_list[0]
    handler = _SUBCOMMANDS.get(group)
    if handler is None:
        groups = ", ".join(sorted(_SUBCOMMANDS))
        print(
            f"Unknown top-level command: {group!r}. Available groups: {groups}. Try 'klygo --help'.",
            file=sys.stderr,
        )
        return 2
    return handler(args_list[1:])


if __name__ == "__main__":
    raise SystemExit(main())
