"""Atomic JSON registry for known Klygo environments."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Optional

from ._locking import file_lock
from ._resources import ensure_layout, layout_paths
from ._security import EnvironmentError, SecurityError, validate_env_name

SCHEMA_VERSION = 1
VALID_STATES = {"CREATING", "INSTALLING", "READY", "DIRTY", "BROKEN", "REMOVING"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EnvironmentRegistry:
    """Thread- and process-safe persistent registry for environment metadata."""

    def __init__(self, root: Optional[Path] = None):
        self._root = root

    def _paths(self) -> dict[str, Path]:
        return ensure_layout(self._root)

    def _lock_path(self) -> Path:
        return self._paths()["locks"] / "registry.lock"

    def _registry_path(self) -> Path:
        return self._paths()["registry"]

    def _read_unlocked(self) -> dict[str, Any]:
        reg_path = self._registry_path()
        if not reg_path.exists():
            return {"schema_version": SCHEMA_VERSION, "environments": {}}
        try:
            data = json.loads(reg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EnvironmentError(
                f"Corrupted environment registry at {reg_path}: {exc}",
                code="CORRUPT_REGISTRY",
                remediation="Inspect or remove the corrupted registry.json file.",
            ) from exc
        if not isinstance(data, dict) or "environments" not in data:
            raise EnvironmentError(
                f"Invalid registry structure in {reg_path}.",
                code="CORRUPT_REGISTRY",
            )
        return data

    def _write_unlocked(self, data: dict[str, Any]) -> None:
        reg_path = self._registry_path()
        reg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = reg_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(reg_path)

    def exists(self, name: str) -> bool:
        validate_env_name(name)
        with file_lock(self._lock_path()):
            data = self._read_unlocked()
            return name in data["environments"]

    def get_record(self, name: str) -> dict[str, Any]:
        validate_env_name(name)
        with file_lock(self._lock_path()):
            data = self._read_unlocked()
            if name not in data["environments"]:
                raise KeyError(f"Environment {name!r} is not registered.")
            return dict(data["environments"][name])

    def list_records(self) -> list[dict[str, Any]]:
        with file_lock(self._lock_path()):
            data = self._read_unlocked()
            return [dict(v) for _, v in sorted(data["environments"].items())]

    def upsert(self, name: str, record: dict[str, Any]) -> dict[str, Any]:
        validate_env_name(name)
        state = record.get("state", "CREATING")
        if state not in VALID_STATES:
            raise ValueError(f"Invalid environment state: {state!r}")
        now = _now_iso()
        with file_lock(self._lock_path()):
            data = self._read_unlocked()
            existing = data["environments"].get(name, {})
            merged = {
                **existing,
                **record,
                "name": name,
                "created_at": existing.get("created_at", now),
                "updated_at": now,
            }
            data["environments"][name] = merged
            self._write_unlocked(data)
            return dict(merged)

    def set_state(self, name: str, state: str, **extra: Any) -> dict[str, Any]:
        if state not in VALID_STATES:
            raise ValueError(f"Invalid environment state: {state!r}")
        with file_lock(self._lock_path()):
            data = self._read_unlocked()
            if name not in data["environments"]:
                raise KeyError(f"Environment {name!r} is not registered.")
            rec = dict(data["environments"][name])
            rec["state"] = state
            rec["updated_at"] = _now_iso()
            rec.update(extra)
            data["environments"][name] = rec
            self._write_unlocked(data)
            return rec

    def remove_record(self, name: str) -> dict[str, Any]:
        validate_env_name(name)
        with file_lock(self._lock_path()):
            data = self._read_unlocked()
            if name not in data["environments"]:
                raise KeyError(f"Environment {name!r} is not registered.")
            removed = data["environments"].pop(name)
            self._write_unlocked(data)
            return dict(removed)
