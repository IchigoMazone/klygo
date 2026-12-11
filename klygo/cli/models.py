"""Command-line handlers for ``klygo models``."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from klygo import models
from klygo.models.load import _get_registry


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, default=str))


def _build_models_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="klygo models", description="Inspect registered Klygo models.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list")
    p_list.add_argument("--task")
    p_list.add_argument("--backend")

    p_details = sub.add_parser("details")
    p_details.add_argument("model_id")

    p_flags = sub.add_parser("flags")
    p_flags.add_argument("model_id")

    return parser


def handle_models(argv: Sequence[str]) -> int:
    """Dispatch ``klygo models`` subcommands."""
    if not argv:
        _build_models_parser().print_help()
        return 0
    args = _build_models_parser().parse_args(list(argv))
    cmd = args.command

    if cmd == "list":
        reg = _get_registry()
        items = []
        for model_id, entry in reg.items():
            details = entry.get("details") or {}
            if args.task and str(details.get("task", "")).lower() != args.task.lower():
                continue
            if args.backend and str(details.get("backend", "")).lower() != args.backend.lower():
                continue
            items.append(model_id)
        _print_json(sorted(items))
    elif cmd == "details":
        _print_json(models.details(args.model_id))
    elif cmd == "flags":
        _print_json(models.flags(args.model_id))
    return 0
