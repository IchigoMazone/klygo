"""Command-line interface for ``klygo env``."""

import argparse
import json
import sys
from typing import Optional, Sequence

from klygo import environments
from ._display import passthrough_native_command
from ._native import require_tool

NATIVE_GROUPS = ("venv", "virtualenv", "uv", "conda", "mamba", "micromamba")


def _print_json(data: object) -> None:
    print(json.dumps(data, indent=2, default=str))


def _handle_native(tool: str, argv: Sequence[str]) -> int:
    if tool == "venv":
        cmd = [sys.executable, "-m", "venv", *argv]
    else:
        exe = require_tool(tool)
        cmd = [exe, *argv]
    return passthrough_native_command(cmd)


def _handle_cache(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="klygo env cache")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("info")
    sub.add_parser("list")
    sub.add_parser("size")
    clean_p = sub.add_parser("clean")
    clean_p.add_argument("--dry-run", action="store_true")
    clean_p.add_argument("--yes", action="store_true")
    prune_p = sub.add_parser("prune")
    prune_p.add_argument("--dry-run", action="store_true")
    prune_p.add_argument("--yes", action="store_true")
    args = parser.parse_args(list(argv))

    if args.action == "info":
        _print_json(environments.cache.info())
    elif args.action == "list":
        _print_json(environments.cache.list())
    elif args.action == "size":
        _print_json(environments.cache.size())
    elif args.action in {"clean", "prune"}:
        if not args.dry_run and not args.yes:
            print("Pass --yes to confirm cache deletion, or --dry-run to preview.", file=sys.stderr)
            return 2
        fn = environments.cache.clean if args.action == "clean" else environments.cache.prune
        _print_json(fn(dry_run=args.dry_run))
    return 0


def _build_env_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="klygo env", description="Manage Klygo Python environments.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create")
    p_create.add_argument("name")
    p_create.add_argument("--mode", choices=("venv", "conda"), default="venv")
    p_create.add_argument("--python")
    p_create.add_argument("--backend")
    p_create.add_argument("--inherit", action="store_true")
    p_create.add_argument("--dep", action="append", default=[])

    p_install = sub.add_parser("install")
    p_install.add_argument("profile")
    p_install.add_argument("--mode", choices=("venv", "conda", "system"), default="venv")
    p_install.add_argument("--backend")
    p_install.add_argument("--workers", type=int, default=1)
    p_install.add_argument("--policy", choices=("reuse", "repair", "recreate"), default="reuse")
    p_install.add_argument("--inherit", action="store_true")
    p_install.add_argument("--offline", action="store_true")
    p_install.add_argument("--allow-system-mutation", action="store_true")

    p_remove = sub.add_parser("remove")
    p_remove.add_argument("name", nargs="?")
    p_remove.add_argument("--all", action="store_true")
    p_remove.add_argument("--dry-run", action="store_true")
    p_remove.add_argument("--yes", action="store_true")

    sub.add_parser("list")

    p_info = sub.add_parser("info")
    p_info.add_argument("name")

    sub.add_parser("current")

    p_reg = sub.add_parser("register")
    p_reg.add_argument("name")
    p_reg.add_argument("path")

    p_unreg = sub.add_parser("unregister")
    p_unreg.add_argument("name")

    p_add = sub.add_parser("add")
    p_add.add_argument("name")
    p_add.add_argument("packages", nargs="+")
    p_add.add_argument("--source")

    p_uninst = sub.add_parser("uninstall")
    p_uninst.add_argument("name")
    p_uninst.add_argument("packages", nargs="+")

    p_upd = sub.add_parser("update")
    p_upd.add_argument("name")
    p_upd.add_argument("packages", nargs="+")

    p_pkgs = sub.add_parser("packages")
    p_pkgs.add_argument("name")

    p_chk = sub.add_parser("check")
    p_chk.add_argument("name")

    p_exp = sub.add_parser("export")
    p_exp.add_argument("name")
    p_exp.add_argument("path")
    p_exp.add_argument("--overwrite", action="store_true")

    p_load = sub.add_parser("load")
    p_load.add_argument("path")
    p_load.add_argument("--name")
    p_load.add_argument("--mode", choices=("venv", "conda"))
    p_load.add_argument("--backend")

    p_sync = sub.add_parser("sync")
    p_sync.add_argument("name")
    p_sync.add_argument("--dry-run", action="store_true")

    p_vars = sub.add_parser("vars")
    p_vars.add_argument("name")

    p_set = sub.add_parser("set")
    p_set.add_argument("name")
    p_set.add_argument("key")
    p_set.add_argument("value")

    p_unset = sub.add_parser("unset")
    p_unset.add_argument("name")
    p_unset.add_argument("key")

    p_clean = sub.add_parser("clean")
    p_clean.add_argument("--dry-run", action="store_true")
    p_clean.add_argument("--yes", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the ``klygo`` CLI."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list or args_list[0] in {"-h", "--help"}:
        print("Usage: klygo env <command|native-tool|cache> [args...]")
        return 0
    if args_list[0] != "env":
        print(f"Unknown top-level command: {args_list[0]!r}. Try 'klygo env --help'.", file=sys.stderr)
        return 2

    rest = args_list[1:]
    if not rest:
        _build_env_parser().print_help()
        return 0
    if rest[0] in NATIVE_GROUPS:
        return _handle_native(rest[0], rest[1:])
    if rest[0] == "cache":
        return _handle_cache(rest[1:])

    args = _build_env_parser().parse_args(rest)
    cmd = args.command

    if cmd == "create":
        if args.mode == "conda":
            env = environments.conda(
                args.name,
                python=args.python,
                backend=args.backend or "conda",
                dependencies=args.dep,
            )
        else:
            env = environments.venv(
                args.name,
                python=args.python,
                backend=args.backend or "uv",
                dependencies=args.dep,
                inherit=args.inherit,
            )
        _print_json({"name": env.name, "type": env.type, "path": str(env.path), "python": str(env.python)})
    elif cmd == "install":
        res = environments.install(
            args.profile,
            mode=args.mode,
            backend=args.backend,
            workers=args.workers,
            policy=args.policy,
            inherit=args.inherit,
            offline=args.offline,
            allow_system_mutation=args.allow_system_mutation,
        )
        items = res if isinstance(res, list) else [res]
        _print_json([{"name": e.name, "type": e.type, "python": str(e.python)} for e in items])
    elif cmd == "remove":
        if not args.dry_run and not args.yes:
            print("Pass --yes to confirm deletion, or --dry-run to preview.", file=sys.stderr)
            return 2
        _print_json(environments.remove(args.name, all=args.all, dry_run=args.dry_run))
    elif cmd == "list":
        _print_json([{"name": e.name, "type": e.type, "path": str(e.path)} for e in environments.list()])
    elif cmd == "info":
        e = environments.get(args.name)
        _print_json({
            "name": e.name,
            "type": e.type,
            "backend": e.backend,
            "manager": e.manager,
            "path": str(e.path),
            "python": str(e.python),
            "version": e.version,
        })
    elif cmd == "current":
        e = environments.current()
        _print_json({"type": e.type, "backend": e.backend, "path": str(e.path), "python": str(e.python)})
    elif cmd == "register":
        e = environments.register(args.name, args.path)
        _print_json({"name": e.name, "type": e.type, "path": str(e.path)})
    elif cmd == "unregister":
        _print_json(environments.unregister(args.name))
    elif cmd == "add":
        e = environments.get(args.name)
        e.install(args.packages, source=args.source)
        _print_json({"name": e.name, "added": args.packages})
    elif cmd == "uninstall":
        e = environments.get(args.name)
        e.uninstall(args.packages)
        _print_json({"name": e.name, "removed": args.packages})
    elif cmd == "update":
        e = environments.get(args.name)
        e.update(args.packages)
        _print_json({"name": e.name, "updated": args.packages})
    elif cmd == "packages":
        _print_json(environments.get(args.name).list())
    elif cmd == "check":
        report = environments.get(args.name).check()
        _print_json(report)
        return 0 if report["ok"] else 1
    elif cmd == "export":
        out = environments.export(args.name, args.path, overwrite=args.overwrite)
        _print_json({"exported": str(out)})
    elif cmd == "load":
        e = environments.load(args.path, name=args.name, mode=args.mode, backend=args.backend)
        _print_json({"name": e.name, "type": e.type, "path": str(e.path)})
    elif cmd == "sync":
        _print_json(environments.get(args.name).sync(dry_run=args.dry_run))
    elif cmd == "vars":
        _print_json(environments.get(args.name).variables)
    elif cmd == "set":
        environments.get(args.name).set(args.key, args.value)
        _print_json({"name": args.name, "set": args.key})
    elif cmd == "unset":
        environments.get(args.name).unset(args.key)
        _print_json({"name": args.name, "unset": args.key})
    elif cmd == "clean":
        if not args.dry_run and not args.yes:
            print("Pass --yes to confirm cleanup, or --dry-run to preview.", file=sys.stderr)
            return 2
        _print_json(environments.clean(dry_run=args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
