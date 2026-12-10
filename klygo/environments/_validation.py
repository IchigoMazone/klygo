"""Preflight, postflight, and structured compatibility checks for environments."""

from pathlib import Path
import shutil
from typing import Any, Mapping, Optional

from ._native import (
    detect_prefix_type,
    find_tool,
    is_executable_python,
    query_interpreter,
    resolve_python_executable,
)
from ._security import ValidationError


def preflight_check(
    *,
    prefix: Path,
    creator: str,
    manager: str,
    min_free_bytes: int = 50 * 1024 * 1024,
) -> None:
    """Validate tool availability, write permissions, and disk space before creation."""
    if not find_tool(creator):
        raise ValidationError(
            f"Creator tool {creator!r} is not installed.",
            code="CREATOR_MISSING",
            remediation=f"Install {creator!r} or select an available creator.",
        )
    if manager != creator and not find_tool(manager):
        raise ValidationError(
            f"Required manager tool {manager!r} is not installed.",
            code="MANAGER_MISSING",
            remediation=f"Install {manager!r} so Klygo can manage dependencies.",
        )
    parent = prefix.parent
    parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(parent)
    if usage.free < min_free_bytes:
        raise ValidationError(
            f"Insufficient disk space in {parent}: {usage.free} bytes free, need {min_free_bytes}.",
            code="DISK_FULL",
        )


def build_check_report(
    *,
    name: str,
    prefix: Path,
    expected_type: str,
    python_exe: Optional[Path],
    expected_config_fp: Optional[str] = None,
    actual_config_fp: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Build a structured diagnostic report with error codes, severity, and remediation."""
    issues: list[dict[str, Any]] = []

    if not prefix.exists():
        issues.append({
            "code": "PREFIX_MISSING",
            "severity": "error",
            "expected": str(prefix),
            "actual": "missing",
            "remediation": f"Recreate environment {name!r} or unregister it.",
        })
        return {"ok": False, "name": name, "issues": issues, "python": None, "packages": []}

    detected = detect_prefix_type(prefix)
    if expected_type != "system" and detected != expected_type:
        issues.append({
            "code": "STRUCTURE_MISMATCH",
            "severity": "error",
            "expected": expected_type,
            "actual": detected or "unknown",
            "remediation": "Verify prefix metadata (pyvenv.cfg or conda-meta).",
        })

    exe = python_exe or resolve_python_executable(prefix, env_type=expected_type)
    if exe is None or not is_executable_python(exe):
        issues.append({
            "code": "INTERPRETER_BROKEN",
            "severity": "error",
            "expected": "executable python",
            "actual": str(exe) if exe else "missing",
            "remediation": f"Repair or recreate environment {name!r}.",
        })
        return {"ok": False, "name": name, "issues": issues, "python": str(exe) if exe else None, "packages": []}

    info = query_interpreter(exe, env=dict(env) if env is not None else None)
    if expected_config_fp and actual_config_fp and expected_config_fp != actual_config_fp:
        issues.append({
            "code": "CONFIG_DRIFT",
            "severity": "warning",
            "expected": expected_config_fp,
            "actual": actual_config_fp,
            "remediation": "Run sync() or recreate() to align environment with profile.",
        })

    ok = not any(item["severity"] == "error" for item in issues)
    return {
        "ok": ok,
        "name": name,
        "type": expected_type,
        "python": info["executable"],
        "version": info["version"],
        "pep668": info["pep668"],
        "packages": info["packages"],
        "issues": issues,
    }
