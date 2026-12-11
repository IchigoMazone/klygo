"""Command-line handlers for ``klygo files``."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from klygo import files


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, default=str))


def _build_files_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="klygo files", description="Inspect, validate, convert, and download files.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info")
    p_info.add_argument("path")

    p_hash = sub.add_parser("hash")
    p_hash.add_argument("path")
    p_hash.add_argument("--algorithm", default="sha256")
    p_hash.add_argument("--length", type=int)

    p_val = sub.add_parser("validate")
    p_val.add_argument("path")
    p_val.add_argument("--format")

    sub.add_parser("formats")

    p_conv = sub.add_parser("convert")
    p_conv.add_argument("source")
    p_conv.add_argument("target")
    p_conv.add_argument("--overwrite", action="store_true")

    p_dl = sub.add_parser("download")
    p_dl.add_argument("source")
    p_dl.add_argument("--destination", default=".")
    p_dl.add_argument("--backend", default="auto")
    p_dl.add_argument("--mode", default="auto")
    p_dl.add_argument("--extract", action="store_true")
    p_dl.add_argument("--overwrite", action="store_true")

    return parser


def handle_files(argv: Sequence[str]) -> int:
    """Dispatch ``klygo files`` subcommands."""
    if not argv:
        _build_files_parser().print_help()
        return 0
    args = _build_files_parser().parse_args(list(argv))
    cmd = args.command

    if cmd == "info":
        _print_json(files.info(args.path))
    elif cmd == "hash":
        _print_json({"algorithm": args.algorithm, "digest": files.hash(args.path, algorithm=args.algorithm, length=args.length)})
    elif cmd == "validate":
        _print_json({"path": args.path, "valid": files.validate(args.path, format=args.format)})
    elif cmd == "formats":
        _print_json(files.formats())
    elif cmd == "convert":
        files.convert(args.source, args.target, overwrite=args.overwrite, verbose=False)
        _print_json({"source": args.source, "target": args.target})
    elif cmd == "download":
        out = files.download(
            args.source,
            destination=args.destination,
            backend=args.backend,
            mode=args.mode,
            extract=args.extract,
            overwrite=args.overwrite,
            verbose=False,
            return_path=True,
        )
        _print_json({"downloaded": str(out)})
    return 0
