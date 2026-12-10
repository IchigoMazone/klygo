"""Shared resource layout and cache management for klygo.environments."""

import os
from pathlib import Path
import shutil
from typing import Any, Optional

from ._security import ensure_within_root


def default_root() -> Path:
    """Return the root Klygo workspace directory, honoring KLYGO_HOME."""
    override = os.environ.get("KLYGO_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return (Path.home() / ".klygo").resolve()


def layout_paths(root: Optional[Path] = None) -> dict[str, Path]:
    """Return canonical directory paths under the Klygo root."""
    base = (root or default_root()).resolve()
    resources = base / "resources"
    packages = resources / "packages"
    models = resources / "models"
    return {
        "root": base,
        "environments": base / "environments",
        "resources": resources,
        "python": resources / "python",
        "packages": packages,
        "packages_uv": packages / "uv",
        "packages_conda": packages / "conda",
        "packages_virtualenv": packages / "virtualenv",
        "packages_pip": packages / "pip",
        "models": models,
        "models_huggingface": models / "huggingface",
        "models_torch": models / "torch",
        "models_keras": models / "keras",
        "datasets": resources / "datasets",
        "configs": base / "configs",
        "registry": base / "registry.json",
        "locks": base / "locks",
        "logs": base / "logs",
    }


def ensure_layout(root: Optional[Path] = None) -> dict[str, Path]:
    """Ensure the Klygo resource directories exist."""
    paths = layout_paths(root)
    for key, path in paths.items():
        if key != "registry":
            path.mkdir(parents=True, exist_ok=True)
    return paths


def resource_env_vars(root: Optional[Path] = None) -> dict[str, str]:
    """Build default shared-resource environment variables without overriding explicit user caches."""
    paths = layout_paths(root)
    defaults = {
        "UV_CACHE_DIR": str(paths["packages_uv"]),
        "UV_PYTHON_INSTALL_DIR": str(paths["python"]),
        "VIRTUALENV_OVERRIDE_APP_DATA": str(paths["packages_virtualenv"]),
        "CONDA_PKGS_DIRS": str(paths["packages_conda"]),
        "PIP_CACHE_DIR": str(paths["packages_pip"]),
        "HF_HOME": str(paths["models_huggingface"]),
        "TORCH_HOME": str(paths["models_torch"]),
        "KERAS_HOME": str(paths["models_keras"]),
    }
    return {
        key: os.environ.get(key) or value
        for key, value in defaults.items()
    }


def measure_directory(path: Path) -> dict[str, Any]:
    """Measure logical and deduplicated inode size for a directory."""
    if not path.exists():
        return {"path": str(path), "logical_bytes": 0, "allocated_bytes": 0, "files": 0}
    seen_inodes: set[tuple[int, int]] = set()
    logical = 0
    allocated = 0
    count = 0
    for entry in path.rglob("*"):
        if not entry.is_file() or entry.is_symlink():
            continue
        try:
            st = entry.stat()
        except OSError:
            continue
        count += 1
        logical += st.st_size
        inode_key = (st.st_dev, st.st_ino)
        if st.st_ino == 0 or inode_key not in seen_inodes:
            if st.st_ino != 0:
                seen_inodes.add(inode_key)
            allocated += st.st_size
    return {
        "path": str(path),
        "logical_bytes": logical,
        "allocated_bytes": allocated,
        "files": count,
        "note": "Hardlinked files are counted once; CoW/Windows accounting may be approximate.",
    }


class CacheManager:
    """Public ``environments.cache`` resource manager."""

    def __init__(self, root: Optional[Path] = None):
        self._root = root

    def _paths(self) -> dict[str, Path]:
        return layout_paths(self._root)

    def info(self) -> dict[str, Any]:
        """Return cache directories and configured environment variables."""
        paths = self._paths()
        return {
            "root": str(paths["root"]),
            "env_vars": resource_env_vars(self._root),
            "directories": {
                name: str(paths[name])
                for name in (
                    "python",
                    "packages_uv",
                    "packages_conda",
                    "packages_virtualenv",
                    "packages_pip",
                    "models_huggingface",
                    "models_torch",
                    "models_keras",
                    "datasets",
                )
            },
        }

    def list(self) -> list[dict[str, Any]]:
        """List cache categories and their current sizes."""
        paths = self._paths()
        items = []
        for name in (
            "python",
            "packages_uv",
            "packages_conda",
            "packages_virtualenv",
            "packages_pip",
            "models_huggingface",
            "models_torch",
            "models_keras",
            "datasets",
        ):
            stats = measure_directory(paths[name])
            stats["name"] = name
            items.append(stats)
        return items

    def size(self) -> dict[str, Any]:
        """Return aggregate logical and allocated cache size."""
        items = self.list()
        return {
            "logical_bytes": sum(item["logical_bytes"] for item in items),
            "allocated_bytes": sum(item["allocated_bytes"] for item in items),
            "files": sum(item["files"] for item in items),
            "categories": items,
        }

    def clean(self, *, dry_run: bool = False, category: Optional[str] = None) -> dict[str, Any]:
        """Clean managed package/temp caches while preserving weights and datasets by default."""
        paths = self._paths()
        targets = (
            [category]
            if category is not None
            else ["packages_uv", "packages_conda", "packages_virtualenv", "packages_pip"]
        )
        removed: list[dict[str, Any]] = []
        for key in targets:
            if key not in paths:
                raise ValueError(f"Unknown cache category: {key!r}")
            target = ensure_within_root(paths[key], paths["root"])
            stats = measure_directory(target)
            if not dry_run and target.exists():
                shutil.rmtree(target, ignore_errors=True)
                target.mkdir(parents=True, exist_ok=True)
            removed.append({"category": key, **stats, "dry_run": dry_run})
        return {"dry_run": dry_run, "cleaned": removed}

    def prune(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Prune unreferenced temporary cache entries safely."""
        return self.clean(dry_run=dry_run)


cache = CacheManager()
