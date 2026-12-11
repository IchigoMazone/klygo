"""Independent Python environment management and shared resource reuse."""

import builtins as _builtins
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

from .base import Environment
from .conda import CondaEnvironment
from .system import SystemEnvironment
from .venv import VenvEnvironment
from ._configuration import (
    clean_environments,
    export_environment,
    load_configuration_spec,
    remove_environments,
)
from ._dependencies import install_packages, run_post_install
from ._fingerprint import actual_fingerprint, config_fingerprint
from ._locking import file_lock
from ._native import (
    create_conda_prefix,
    create_venv_prefix,
    detect_prefix_type,
    query_interpreter,
    resolve_python_executable,
)
from ._profiles import get_profile, list_profiles
from ._registry import EnvironmentRegistry
from ._resources import cache, ensure_layout, layout_paths, resource_env_vars
from ._security import EnvironmentError, SecurityError, ValidationError, validate_env_name, validate_safe_path
from ._validation import preflight_check

__all__ = [
    "Environment",
    "SystemEnvironment",
    "VenvEnvironment",
    "CondaEnvironment",
    "venv",
    "conda",
    "install",
    "register",
    "unregister",
    "get",
    "list",
    "current",
    "exists",
    "remove",
    "export",
    "load",
    "clean",
    "cache",
]


def _instantiate_from_record(rec: dict[str, Any], *, root: Optional[Path] = None) -> Environment:
    env_type = rec["type"]
    name = rec["name"]
    prefix = Path(rec["canonical_prefix"])
    python_exe = Path(rec["python_executable"]) if rec.get("python_executable") else None
    reg = EnvironmentRegistry(root)
    if env_type == "system":
        return SystemEnvironment(name=name, python_exe=python_exe, root=root, registry=reg)
    if env_type == "venv":
        return VenvEnvironment(
            name=name,
            path=prefix,
            backend=rec.get("creator", "uv"),
            python_exe=python_exe,
            root=root,
            registry=reg,
        )
    if env_type == "conda":
        return CondaEnvironment(
            name=name,
            path=prefix,
            backend=rec.get("creator", "conda"),
            python_exe=python_exe,
            root=root,
            registry=reg,
        )
    raise ValueError(f"Unknown environment type in registry: {env_type!r}")


def current(*, root: Optional[Path] = None) -> SystemEnvironment:
    """Return a SystemEnvironment wrapping the current Python interpreter without creating a prefix."""
    return SystemEnvironment(root=root)


def exists(name: str, *, root: Optional[Path] = None) -> bool:
    """Return True if ``name`` is registered."""
    return EnvironmentRegistry(root).exists(name)


def get(name: str, *, root: Optional[Path] = None) -> Environment:
    """Look up a registered environment by name."""
    rec = EnvironmentRegistry(root).get_record(name)
    return _instantiate_from_record(rec, root=root)


def list(*, root: Optional[Path] = None) -> _builtins.list[Environment]:
    """List all registered environments."""
    return [_instantiate_from_record(rec, root=root) for rec in EnvironmentRegistry(root).list_records()]


def venv(
    name: str,
    python: Optional[str] = None,
    path: Optional[str | Path] = None,
    backend: str = "uv",
    dependencies: Optional[Sequence[str]] = None,
    *,
    inherit: bool = False,
    offline: bool = False,
    seed: bool = False,
    root: Optional[Path] = None,
) -> VenvEnvironment:
    """Create and register a VenvEnvironment using ``uv``, ``venv``, or ``virtualenv``."""
    validate_env_name(name)
    paths = ensure_layout(root)
    prefix = validate_safe_path(path) if path is not None else (paths["environments"] / name).resolve()
    reg = EnvironmentRegistry(root)
    lock_path = paths["locks"] / f"env-{name}.lock"
    reqs = _builtins.list(dependencies or ())

    preflight_check(prefix=prefix, creator=backend, manager="uv")
    cfg_fp = config_fingerprint(mode="venv", python=python, backend=backend, requirements=reqs, inherit=inherit)

    with file_lock(lock_path):
        reg.upsert(
            name,
            {
                "canonical_prefix": str(prefix),
                "ownership": path is None,
                "type": "venv",
                "creator": backend,
                "manager": "uv pip",
                "inherit": inherit,
                "requirements": reqs,
                "config_fingerprint": cfg_fp,
                "state": "CREATING",
            },
        )
        try:
            create_venv_prefix(
                prefix,
                creator=backend,
                python=python,
                inherit=inherit,
                seed=seed,
                offline=offline,
                env=resource_env_vars(root),
                log_path=paths["logs"] / f"{name}.log",
            )
            exe = resolve_python_executable(prefix, env_type="venv")
            if exe is None:
                raise ValidationError(f"Venv created at {prefix} without a Python executable.", code="INTERPRETER_MISSING")
            if reqs:
                reg.set_state(name, "INSTALLING", python_executable=str(exe))
                install_packages(
                    env_type="venv",
                    prefix=prefix,
                    python_exe=exe,
                    packages=reqs,
                    offline=offline,
                    env=resource_env_vars(root),
                    log_path=paths["logs"] / f"{name}.log",
                )
            info = query_interpreter(exe)
            act_fp = actual_fingerprint(
                python_executable=info["executable"],
                python_version=info["version"],
                packages=info["packages"],
            )
            reg.set_state(name, "READY", python_executable=str(exe), actual_fingerprint=act_fp)
        except BaseException:
            reg.set_state(name, "BROKEN")
            raise
    return VenvEnvironment(name=name, path=prefix, backend=backend, python_exe=exe, root=root, registry=reg)


def conda(
    name: str,
    python: Optional[str] = None,
    path: Optional[str | Path] = None,
    backend: str = "conda",
    dependencies: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    *,
    offline: bool = False,
    root: Optional[Path] = None,
) -> CondaEnvironment:
    """Create and register a CondaEnvironment using ``conda``, ``mamba``, or ``micromamba``."""
    validate_env_name(name)
    paths = ensure_layout(root)
    prefix = validate_safe_path(path) if path is not None else (paths["environments"] / name).resolve()
    reg = EnvironmentRegistry(root)
    lock_path = paths["locks"] / f"env-{name}.lock"
    reqs = _builtins.list(dependencies or ())
    chans = _builtins.list(channels or ("conda-forge",))

    preflight_check(prefix=prefix, creator=backend, manager="conda")
    cfg_fp = config_fingerprint(
        mode="conda",
        python=python,
        backend=backend,
        requirements=reqs,
        channels=chans,
    )

    with file_lock(lock_path):
        reg.upsert(
            name,
            {
                "canonical_prefix": str(prefix),
                "ownership": path is None,
                "type": "conda",
                "creator": backend,
                "manager": "conda",
                "channels": chans,
                "requirements": reqs,
                "config_fingerprint": cfg_fp,
                "state": "CREATING",
            },
        )
        try:
            create_conda_prefix(
                prefix,
                creator=backend,
                python=python,
                channels=chans,
                offline=offline,
                env=resource_env_vars(root),
                log_path=paths["logs"] / f"{name}.log",
            )
            exe = resolve_python_executable(prefix, env_type="conda")
            if exe is None:
                raise ValidationError(f"Conda prefix at {prefix} has no Python interpreter.", code="INTERPRETER_MISSING")
            if reqs:
                reg.set_state(name, "INSTALLING", python_executable=str(exe))
                install_packages(
                    env_type="conda",
                    prefix=prefix,
                    python_exe=exe,
                    packages=reqs,
                    channels=chans,
                    offline=offline,
                    env=resource_env_vars(root),
                    log_path=paths["logs"] / f"{name}.log",
                )
            info = query_interpreter(exe)
            act_fp = actual_fingerprint(
                python_executable=info["executable"],
                python_version=info["version"],
                packages=info["packages"],
            )
            reg.set_state(name, "READY", python_executable=str(exe), actual_fingerprint=act_fp)
        except BaseException:
            reg.set_state(name, "BROKEN")
            raise
    return CondaEnvironment(name=name, path=prefix, backend=backend, python_exe=exe, root=root, registry=reg)


def register(name: str, path: str | Path, *, root: Optional[Path] = None) -> Environment:
    """Detect and register an existing prefix without claiming deletion ownership."""
    validate_env_name(name)
    prefix = validate_safe_path(path, must_exist=True)
    detected = detect_prefix_type(prefix)
    if detected is None:
        raise ValidationError(
            f"Could not detect Venv (pyvenv.cfg) or Conda (conda-meta) structure at {prefix}.",
            code="UNKNOWN_PREFIX",
        )
    exe = resolve_python_executable(prefix, env_type=detected)
    if exe is None:
        raise ValidationError(f"No Python interpreter found inside {prefix}.", code="INTERPRETER_MISSING")
    info = query_interpreter(exe)
    act_fp = actual_fingerprint(
        python_executable=info["executable"],
        python_version=info["version"],
        packages=info["packages"],
    )
    reg = EnvironmentRegistry(root)
    rec = reg.upsert(
        name,
        {
            "canonical_prefix": str(prefix),
            "ownership": False,
            "type": detected,
            "creator": detected,
            "manager": "uv pip" if detected == "venv" else "conda",
            "python_executable": str(exe),
            "actual_fingerprint": act_fp,
            "state": "READY",
        },
    )
    return _instantiate_from_record(rec, root=root)


def unregister(name: str, *, root: Optional[Path] = None) -> dict[str, Any]:
    """Remove environment metadata from the registry without deleting prefix data."""
    return EnvironmentRegistry(root).remove_record(name)


def install(
    profile: str | Sequence[str],
    *,
    mode: str = "venv",
    backend: Optional[str] = None,
    workers: int = 1,
    policy: str = "reuse",
    inherit: bool = False,
    offline: bool = False,
    allow_system_mutation: bool = False,
    root: Optional[Path] = None,
) -> Environment | _builtins.list[Environment]:
    """Install one profile, a list of profiles, or ``'all'`` profiles into independent environments."""
    if profile == "all":
        names = list_profiles()
    elif isinstance(profile, str):
        names = [profile]
    else:
        names = _builtins.list(profile)

    if mode == "conda" and inherit:
        raise ValueError("Conda has no equivalent to --inherit / system-site-packages.")
    if policy not in {"reuse", "repair", "recreate"}:
        raise ValueError(f"Unsupported policy {policy!r}; expected 'reuse', 'repair', or 'recreate'.")

    def _install_one(prof_name: str) -> Environment:
        spec = get_profile(prof_name)
        deps = _builtins.list(spec.get("dependencies", ()))
        py_req = spec.get("python")

        if mode == "system":
            sys_env = current(root=root)
            if spec.get("python_locked") and py_req and not sys_env.version.startswith(str(py_req)):
                raise ValidationError(
                    f"Profile {prof_name!r} locks Python {py_req}, but system is {sys_env.version}.",
                    code="PYTHON_MISMATCH",
                    remediation="Use mode='venv' or mode='conda' instead of mode='system'.",
                )
            sys_env.install(deps, offline=offline, allow_system_mutation=allow_system_mutation)
            return sys_env

        reg = EnvironmentRegistry(root)
        if reg.exists(prof_name):
            rec = reg.get_record(prof_name)
            state = rec.get("state")
            if policy == "reuse" and state == "READY":
                return _instantiate_from_record(rec, root=root)
            if policy == "recreate":
                remove(prof_name, root=root)
            elif policy == "reuse" and state != "READY":
                raise EnvironmentError(
                    f"Existing environment {prof_name!r} is in state {state!r}; use policy='repair' or 'recreate'.",
                    code="ENV_NOT_READY",
                )

        post_steps = _builtins.list(spec.get("post_install", ()))
        created_env: Environment
        if mode == "venv":
            created_env = venv(
                name=prof_name,
                python=py_req,
                backend=backend or "uv",
                dependencies=deps,
                inherit=inherit,
                offline=offline,
                root=root,
            )
        elif mode == "conda":
            created_env = conda(
                name=prof_name,
                python=py_req,
                backend=backend or "conda",
                dependencies=deps,
                offline=offline,
                root=root,
            )
        else:
            raise ValueError(f"Unsupported environment mode {mode!r}; expected 'venv', 'conda', or 'system'.")

        if post_steps:
            paths = ensure_layout(root)
            run_post_install(
                prefix=created_env.path,
                python_exe=created_env.python,
                steps=post_steps,
                env=created_env.environ,
                log_path=paths["logs"] / f"{prof_name}.log",
            )
            created_env._refresh_actual_fingerprint()
        return created_env

    if len(names) == 1 and isinstance(profile, str) and profile != "all":
        return _install_one(names[0])

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return _builtins.list(pool.map(_install_one, names))
    return [_install_one(n) for n in names]


def remove(
    name: Optional[str] = None,
    *,
    all: bool = False,
    dry_run: bool = False,
    root: Optional[Path] = None,
) -> dict[str, Any]:
    """Delete owned inactive environments."""
    return remove_environments(name=name, all=all, dry_run=dry_run, root=root)


def export(
    name: str,
    path: str | Path,
    *,
    overwrite: bool = False,
    include_secrets: bool = False,
    root: Optional[Path] = None,
) -> Path:
    """Export a registered environment's configuration to ``path``."""
    env = get(name, root=root)
    return export_environment(env, path, overwrite=overwrite, include_secrets=include_secrets)


def load(
    path: str | Path,
    *,
    name: Optional[str] = None,
    mode: Optional[str] = None,
    backend: Optional[str] = None,
    root: Optional[Path] = None,
) -> Environment:
    """Restore an environment from an exported directory, requirements.txt, environment.yml, or pyproject.toml."""
    spec = load_configuration_spec(path)
    env_name = name or spec["name"]
    target_mode = mode or spec["kind"]
    if target_mode == "conda":
        env = conda(
            name=env_name,
            python=spec.get("python"),
            backend=backend or "conda",
            dependencies=spec.get("dependencies"),
            channels=spec.get("channels"),
            root=root,
        )
        if spec.get("pip_dependencies"):
            env.install(spec["pip_dependencies"], source="pip")
    else:
        env = venv(
            name=env_name,
            python=spec.get("python"),
            backend=backend or "uv",
            dependencies=spec.get("dependencies"),
            root=root,
        )
    for k, v in spec.get("variables", {}).items():
        env.set(k, v)
    return env


def clean(*, dry_run: bool = False, root: Optional[Path] = None) -> dict[str, Any]:
    """Safely clean failed prefixes and temporary caches."""
    return clean_environments(dry_run=dry_run, root=root)
