"""Base Environment contract for System, Venv, and Conda environments."""

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from ._dependencies import install_packages, uninstall_packages, update_packages
from ._fingerprint import actual_fingerprint
from ._locking import acquire_lease, file_lock
from ._native import query_interpreter
from ._registry import EnvironmentRegistry
from ._resources import layout_paths, resource_env_vars
from ._security import validate_env_name
from ._validation import build_check_report


class Environment:
    """Common interface for managing an isolated or system Python environment."""

    env_type: str = "base"

    def __init__(
        self,
        *,
        name: str,
        path: Path,
        backend: str,
        manager: str,
        python_exe: Path,
        root: Optional[Path] = None,
        registry: Optional[EnvironmentRegistry] = None,
    ) -> None:
        self._name = validate_env_name(name)
        self._path = Path(path).expanduser().resolve()
        self._backend = backend
        self._manager = manager
        self._python = Path(python_exe)
        self._root = root
        self._registry = registry or EnvironmentRegistry(root)

    @property
    def name(self) -> str:
        return self._name

    @property
    def path(self) -> Path:
        return self._path

    @property
    def type(self) -> str:
        return self.env_type

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def manager(self) -> str:
        return self._manager

    @property
    def python(self) -> Path:
        return self._python

    @property
    def version(self) -> str:
        return str(query_interpreter(self._python, env=self.environ)["version"])

    @property
    def variables(self) -> dict[str, str]:
        try:
            rec = self._registry.get_record(self._name)
            return dict(rec.get("variables", {}))
        except KeyError:
            return {}

    @property
    def dependencies(self) -> list[dict[str, str]]:
        return list(query_interpreter(self._python, env=self.environ)["packages"])

    @property
    def environ(self) -> dict[str, str]:
        """Complete child-process environment mapping without mutating parent os.environ."""
        merged = dict(os.environ)
        # Strip notebook-only matplotlib inline backend unless explicitly set on this env.
        if merged.get("MPLBACKEND", "").startswith("module://"):
            merged.pop("MPLBACKEND", None)
        merged.update(resource_env_vars(self._root))
        merged.update(self._activation_environ())
        merged.update(self.variables)
        return merged

    def _activation_environ(self) -> dict[str, str]:
        return {}

    def _lock_path(self) -> Path:
        return layout_paths(self._root)["locks"] / f"env-{self._name}.lock"

    def _log_path(self) -> Path:
        return layout_paths(self._root)["logs"] / f"{self._name}.log"

    def _refresh_actual_fingerprint(self) -> None:
        if not self._registry.exists(self._name):
            return
        info = query_interpreter(self._python, env=self.environ)
        fp = actual_fingerprint(
            python_executable=info["executable"],
            python_version=info["version"],
            packages=info["packages"],
        )
        self._registry.set_state(self._name, "READY", actual_fingerprint=fp)

    def install(
        self,
        packages: Sequence[str] | str,
        *,
        source: Optional[str] = None,
        channels: Sequence[str] = (),
        offline: bool = False,
        allow_system_mutation: bool = False,
    ) -> "Environment":
        """Install one or more packages into this environment."""
        items = [packages] if isinstance(packages, str) else list(packages)
        with file_lock(self._lock_path()):
            install_packages(
                env_type=self.env_type,
                prefix=self._path,
                python_exe=self._python,
                packages=items,
                source=source,
                channels=channels,
                offline=offline,
                allow_system_mutation=allow_system_mutation,
                env=self.environ,
                log_path=self._log_path(),
            )
            self._refresh_actual_fingerprint()
        return self

    def uninstall(
        self,
        packages: Sequence[str] | str,
        *,
        source: Optional[str] = None,
        allow_system_mutation: bool = False,
    ) -> "Environment":
        """Remove one or more packages from this environment."""
        items = [packages] if isinstance(packages, str) else list(packages)
        with file_lock(self._lock_path()):
            uninstall_packages(
                env_type=self.env_type,
                prefix=self._path,
                python_exe=self._python,
                packages=items,
                source=source,
                allow_system_mutation=allow_system_mutation,
                env=self.environ,
                log_path=self._log_path(),
            )
            self._refresh_actual_fingerprint()
        return self

    def update(
        self,
        packages: Sequence[str] | str,
        *,
        channels: Sequence[str] = (),
        offline: bool = False,
        allow_system_mutation: bool = False,
    ) -> "Environment":
        """Update one or more packages in this environment."""
        items = [packages] if isinstance(packages, str) else list(packages)
        with file_lock(self._lock_path()):
            update_packages(
                env_type=self.env_type,
                prefix=self._path,
                python_exe=self._python,
                packages=items,
                channels=channels,
                offline=offline,
                allow_system_mutation=allow_system_mutation,
                env=self.environ,
                log_path=self._log_path(),
            )
            self._refresh_actual_fingerprint()
        return self

    def list(self) -> list[dict[str, str]]:
        """List installed packages in this environment."""
        return self.dependencies

    def check(self) -> dict[str, Any]:
        """Validate structure, interpreter, and configuration state."""
        expected_fp = None
        if self._registry.exists(self._name):
            expected_fp = self._registry.get_record(self._name).get("config_fingerprint")
        return build_check_report(
            name=self._name,
            prefix=self._path,
            expected_type=self.env_type,
            python_exe=self._python,
            expected_config_fp=expected_fp,
            env=self.environ,
        )

    def sync(
        self,
        requirements: Sequence[str] | None = None,
        *,
        dry_run: bool = False,
        offline: bool = False,
        allow_system_mutation: bool = False,
    ) -> dict[str, Any]:
        """Synchronize missing requirements into the environment without removing unmanaged packages."""
        target_reqs = list(requirements or [])
        if not target_reqs and self._registry.exists(self._name):
            target_reqs = list(self._registry.get_record(self._name).get("requirements", []))
        installed = {pkg["name"].lower() for pkg in self.dependencies}
        missing = [
            req for req in target_reqs
            if req.split("==")[0].split(">=")[0].split("<=")[0].split("~=")[0].split("[")[0].strip().lower()
            not in installed
        ]
        if not dry_run and missing:
            self.install(missing, offline=offline, allow_system_mutation=allow_system_mutation)
        return {"dry_run": dry_run, "missing": missing, "installed_count": len(installed)}

    def export(self, path: str | Path) -> Path:
        """Export this environment's configuration to ``path``."""
        from ._configuration import export_environment

        return export_environment(self, path)

    def set(self, key: str, value: str) -> "Environment":
        """Persist an explicit environment variable override for this environment."""
        if not isinstance(key, str) or not key.strip() or "=" in key:
            raise ValueError(f"Invalid environment variable name: {key!r}")
        with file_lock(self._lock_path()):
            if not self._registry.exists(self._name):
                raise KeyError(f"Environment {self._name!r} must be registered before setting variables.")
            rec = self._registry.get_record(self._name)
            vars_map = dict(rec.get("variables", {}))
            vars_map[key] = str(value)
            self._registry.upsert(self._name, {"variables": vars_map})
        return self

    def unset(self, key: str) -> "Environment":
        """Remove an explicit environment variable override."""
        with file_lock(self._lock_path()):
            if not self._registry.exists(self._name):
                raise KeyError(f"Environment {self._name!r} is not registered.")
            rec = self._registry.get_record(self._name)
            vars_map = dict(rec.get("variables", {}))
            vars_map.pop(key, None)
            self._registry.upsert(self._name, {"variables": vars_map})
        return self

    @contextmanager
    def lease(self) -> Iterator[dict[str, Any]]:
        """Acquire a shared read lease protecting the environment during child execution."""
        locks_root = layout_paths(self._root)["locks"]
        with acquire_lease(locks_root, self._name, exclusive_lock_path=self._lock_path()) as payload:
            yield payload
