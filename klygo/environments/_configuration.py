"""Configuration export/load, dotenv parsing, and safe cleanup operations."""

from pathlib import Path
import shlex
import shutil
from typing import Any, Mapping, Optional

import yaml

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

from ._locking import active_leases, file_lock
from ._registry import EnvironmentRegistry
from ._resources import cache, layout_paths, measure_directory
from ._security import (
    SecurityError,
    ValidationError,
    ensure_within_root,
    redact_mapping,
    validate_env_name,
    validate_safe_path,
)


def format_dotenv(variables: Mapping[str, str], *, redact: bool = True) -> str:
    """Format explicit variables into properly quoted dotenv lines."""
    source = redact_mapping(variables) if redact else dict(variables)
    lines = []
    for key, val in sorted(source.items()):
        escaped = str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        lines.append(f'{key}="{escaped}"')
    return "\n".join(lines) + ("\n" if lines else "")


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse dotenv content with quoting support and without shell execution."""
    result: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            quote = val[0]
            inner = val[1:-1]
            if quote == '"':
                inner = inner.replace("\\n", "\n").replace('\\"', '"').replace("\\\\", "\\")
            val = inner
        else:
            try:
                parts = shlex.split(val, posix=True)
                val = parts[0] if len(parts) == 1 else val
            except ValueError:
                pass
        if key:
            result[key] = val
    return result


def export_environment(
    env: Any,
    path: str | Path,
    *,
    overwrite: bool = False,
    include_secrets: bool = False,
) -> Path:
    """Export environment configuration outside its prefix without secrets by default."""
    target = validate_safe_path(path)
    packages = env.dependencies
    variables = env.variables if include_secrets else redact_mapping(env.variables)

    if target.suffix in {".yml", ".yaml"} or (env.type == "conda" and not target.suffix):
        out_file = target if target.suffix in {".yml", ".yaml"} else target / "environment.yml"
        if out_file.exists() and not overwrite:
            raise FileExistsError(f"Export destination already exists: {out_file}")
        out_file.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "name": env.name,
            "channels": ["conda-forge"],
            "dependencies": [
                f"python={env.version}",
                {"pip": [f"{p['name']}=={p['version']}" for p in packages]},
            ],
        }
        if variables:
            payload["variables"] = variables
        out_file.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return out_file

    # Directory export for Venv / System
    out_dir = target if target.suffix == "" else target.parent
    req_file = target if target.suffix == ".txt" else out_dir / "requirements.txt"
    if req_file.exists() and not overwrite:
        raise FileExistsError(f"Export destination already exists: {req_file}")
    out_dir.mkdir(parents=True, exist_ok=True)
    req_lines = [f"{p['name']}=={p['version']}" for p in packages]
    req_file.write_text("\n".join(req_lines) + ("\n" if req_lines else ""), encoding="utf-8")
    if target.suffix == "":
        (out_dir / ".python-version").write_text(f"{env.version}\n", encoding="utf-8")
        if variables:
            (out_dir / ".env").write_text(format_dotenv(variables, redact=not include_secrets), encoding="utf-8")
    return req_file


def load_configuration_spec(path: str | Path) -> dict[str, Any]:
    """Parse an exported directory, requirements.txt, environment.yml, or pyproject.toml."""
    source = validate_safe_path(path, must_exist=True)
    if source.is_dir():
        if (source / "environment.yml").is_file():
            return load_configuration_spec(source / "environment.yml")
        req = source / "requirements.txt"
        if not req.is_file():
            raise ValidationError(f"No requirements.txt or environment.yml found in {source}", code="INVALID_EXPORT")
        spec = load_configuration_spec(req)
        py_ver = source / ".python-version"
        if py_ver.is_file():
            spec["python"] = py_ver.read_text(encoding="utf-8").strip()
        dotenv = source / ".env"
        if dotenv.is_file():
            spec["variables"] = parse_dotenv(dotenv.read_text(encoding="utf-8"))
        return spec

    if source.suffix in {".yml", ".yaml"}:
        data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        deps: list[str] = []
        pip_deps: list[str] = []
        python_ver: Optional[str] = None
        for item in data.get("dependencies", []):
            if isinstance(item, str):
                if item.startswith("python="):
                    python_ver = item.split("=", 1)[1]
                else:
                    deps.append(item)
            elif isinstance(item, dict) and "pip" in item:
                pip_deps.extend(str(p) for p in item["pip"])
        return {
            "kind": "conda",
            "name": data.get("name") or source.stem,
            "python": python_ver,
            "channels": list(data.get("channels", [])),
            "dependencies": deps,
            "pip_dependencies": pip_deps,
            "variables": dict(data.get("variables", {})),
        }

    if source.name == "pyproject.toml":
        data = tomllib.loads(source.read_text(encoding="utf-8"))
        proj = data.get("project", {})
        return {
            "kind": "venv",
            "name": proj.get("name") or source.parent.name,
            "python": None,
            "dependencies": list(proj.get("dependencies", [])),
            "variables": {},
        }

    # requirements.txt
    lines = [
        ln.strip()
        for ln in source.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    return {
        "kind": "venv",
        "name": source.parent.name or source.stem,
        "python": None,
        "dependencies": lines,
        "variables": {},
    }


def remove_environments(
    *,
    name: Optional[str] = None,
    all: bool = False,
    dry_run: bool = False,
    root: Optional[Path] = None,
) -> dict[str, Any]:
    """Delete owned inactive environment prefixes safely; never delete System or external prefixes."""
    paths = layout_paths(root)
    reg = EnvironmentRegistry(root)
    records = reg.list_records() if all else [reg.get_record(validate_env_name(name or ""))]

    results: list[dict[str, Any]] = []
    for rec in records:
        env_name = rec["name"]
        env_type = rec.get("type")
        owned = bool(rec.get("ownership", False))
        prefix = Path(rec["canonical_prefix"])

        if env_type == "system" or not owned:
            results.append({
                "name": env_name,
                "action": "skipped",
                "reason": "System or non-owned prefixes are never deleted; use unregister().",
            })
            continue

        leases = active_leases(paths["locks"], env_name)
        if leases:
            raise SecurityError(
                f"Cannot remove environment {env_name!r} while {len(leases)} active lease(s) are held.",
                code="ENV_IN_USE",
            )

        target = ensure_within_root(prefix, paths["environments"])
        stats = measure_directory(target)
        if not dry_run:
            lock_path = paths["locks"] / f"env-{env_name}.lock"
            with file_lock(lock_path):
                reg.set_state(env_name, "REMOVING")
                if target.exists():
                    shutil.rmtree(target)
                reg.remove_record(env_name)
        results.append({
            "name": env_name,
            "action": "would_remove" if dry_run else "removed",
            "path": str(target),
            **stats,
        })
    return {"dry_run": dry_run, "results": results}


def clean_environments(*, dry_run: bool = False, root: Optional[Path] = None) -> dict[str, Any]:
    """Safely clean failed (BROKEN) owned prefixes without leases and temporary files."""
    paths = layout_paths(root)
    reg = EnvironmentRegistry(root)
    cleaned: list[dict[str, Any]] = []

    for rec in reg.list_records():
        env_name = rec["name"]
        if rec.get("state") != "BROKEN" or not rec.get("ownership", False):
            continue
        if active_leases(paths["locks"], env_name):
            continue
        prefix = Path(rec["canonical_prefix"])
        target = ensure_within_root(prefix, paths["environments"])
        stats = measure_directory(target)
        if not dry_run:
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            reg.remove_record(env_name)
        cleaned.append({"name": env_name, "reason": "broken_owned_prefix", **stats})

    cache_report = cache.clean(dry_run=dry_run) if root is None else _clean_root_cache(root, dry_run=dry_run)
    return {"dry_run": dry_run, "environments": cleaned, "cache": cache_report}


def _clean_root_cache(root: Path, *, dry_run: bool) -> dict[str, Any]:
    from ._resources import CacheManager

    return CacheManager(root).clean(dry_run=dry_run)
