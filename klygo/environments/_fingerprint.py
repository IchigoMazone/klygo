"""Canonical configuration and actual-state SHA-256 fingerprinting."""

import hashlib
import json
import platform
import sys
from typing import Any, Mapping, Sequence

from ._security import redact_mapping


def _stable_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)


def config_fingerprint(
    *,
    mode: str,
    python: str | None,
    backend: str,
    requirements: Sequence[str] = (),
    channels: Sequence[str] = (),
    inherit: bool = False,
    variables: Mapping[str, str] | None = None,
) -> str:
    """Compute a SHA-256 fingerprint of normalized environment configuration."""
    payload = {
        "mode": mode,
        "python": python or "",
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "backend": backend,
        "requirements": sorted(str(r).strip() for r in requirements),
        "channels": list(channels),
        "inherit": bool(inherit),
        "variables": redact_mapping(variables or {}),
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def actual_fingerprint(
    *,
    python_executable: str,
    python_version: str,
    packages: Mapping[str, str] | Sequence[Mapping[str, Any]],
) -> str:
    """Compute a SHA-256 fingerprint of actual target interpreter and installed packages."""
    if isinstance(packages, Mapping):
        pkg_list = sorted((str(k).lower(), str(v)) for k, v in packages.items())
    else:
        pkg_list = sorted(
            (str(item.get("name", "")).lower(), str(item.get("version", "")))
            for item in packages
        )
    payload = {
        "python_executable": str(python_executable),
        "python_version": str(python_version),
        "platform": sys.platform,
        "packages": pkg_list,
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()
