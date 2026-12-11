"""Unified package manager adapters (uv pip for Venv/System, conda/pip for Conda)."""

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ._display import run_logged_command
from ._native import query_interpreter, require_tool
from ._security import EnvironmentError, SecurityError


def _ensure_system_allowed(env_type: str, allow_system_mutation: bool, pep668: bool) -> None:
    if env_type == "system" and not allow_system_mutation:
        raise SecurityError(
            "SystemEnvironment mutations require explicit authorization (allow_system_mutation=True).",
            code="SYSTEM_MUTATION_DENIED",
            remediation="Use a dedicated VenvEnvironment or CondaEnvironment, or explicitly authorize system mutation.",
        )
    if env_type == "system" and pep668:
        raise SecurityError(
            "Target Python is marked EXTERNALLY-MANAGED (PEP 668); refusing to bypass system protection.",
            code="PEP668_PROTECTED",
            remediation="Create a Venv or Conda environment instead of mutating an externally managed Python.",
        )


def install_packages(
    *,
    env_type: str,
    prefix: Path,
    python_exe: Path,
    packages: Sequence[str],
    source: Optional[str] = None,
    channels: Sequence[str] = (),
    offline: bool = False,
    allow_system_mutation: bool = False,
    env: Optional[Mapping[str, str]] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Install packages into target environment using its prescribed fixed manager."""
    specs = [str(p).strip() for p in packages if str(p).strip()]
    if not specs:
        return

    info = query_interpreter(python_exe, env=dict(env) if env is not None else None)
    _ensure_system_allowed(env_type, allow_system_mutation, bool(info.get("pep668")))

    if env_type in {"venv", "system"}:
        if source == "conda":
            raise ValueError("Conda package source is unavailable for Venv/System environments.")
        uv_exe = require_tool("uv", remediation="Install uv to manage Venv/System packages.")
        argv = [uv_exe, "pip", "install", "--python", str(python_exe)]
        if env_type == "system" and info.get("prefix") == info.get("base_prefix"):
            argv.append("--system")
        if offline:
            argv.append("--offline")
        argv.extend(specs)
    elif env_type == "conda":
        if source == "pip":
            argv = [str(python_exe), "-m", "pip", "install"]
            if offline:
                argv.append("--no-index")
            argv.extend(specs)
        else:
            conda_exe = require_tool("conda", remediation="Conda executable is required as the fixed Conda manager.")
            argv = [conda_exe, "install", "--prefix", str(prefix), "-y"]
            if offline:
                argv.append("--offline")
            for ch in channels:
                argv.extend(["-c", ch])
            argv.extend(specs)
    else:
        raise ValueError(f"Unsupported environment type: {env_type!r}")

    rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name="install", log_path=log_path)
    if rc != 0:
        tail = "\n".join(output[-10:])
        raise EnvironmentError(f"Package installation failed (exit {rc}): {tail}", code="INSTALL_FAILED")


def run_post_install(
    *,
    prefix: Path,
    python_exe: Path,
    steps: Sequence[Sequence[str]],
    env: Optional[Mapping[str, str]] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Execute optional post-install commands inside a provisioned environment."""
    if not steps:
        return
    uv_exe = require_tool("uv", remediation="Install uv to run post-install commands.")
    for step in steps:
        argv = [
            str(part)
            .replace("{python}", str(python_exe))
            .replace("{py_bin}", str(python_exe))
            .replace("{prefix}", str(prefix))
            .replace("{venv_dir}", str(prefix))
            .replace("{uv}", uv_exe)
            for part in step
        ]
        if not argv:
            continue
        rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name="post_install", log_path=log_path)
        if rc != 0:
            tail = "\n".join(output[-10:])
            raise EnvironmentError(f"Post-install command failed (exit {rc}): {tail}", code="INSTALL_FAILED")


def uninstall_packages(
    *,
    env_type: str,
    prefix: Path,
    python_exe: Path,
    packages: Sequence[str],
    source: Optional[str] = None,
    allow_system_mutation: bool = False,
    env: Optional[Mapping[str, str]] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Remove packages from target environment using its prescribed fixed manager."""
    specs = [str(p).strip() for p in packages if str(p).strip()]
    if not specs:
        return

    info = query_interpreter(python_exe, env=dict(env) if env is not None else None)
    _ensure_system_allowed(env_type, allow_system_mutation, bool(info.get("pep668")))

    if env_type in {"venv", "system"}:
        uv_exe = require_tool("uv", remediation="Install uv to manage Venv/System packages.")
        argv = [uv_exe, "pip", "uninstall", "--python", str(python_exe), *specs]
    elif env_type == "conda":
        if source == "pip":
            argv = [str(python_exe), "-m", "pip", "uninstall", "-y", *specs]
        else:
            conda_exe = require_tool("conda")
            argv = [conda_exe, "remove", "--prefix", str(prefix), "-y", *specs]
    else:
        raise ValueError(f"Unsupported environment type: {env_type!r}")

    rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name="uninstall", log_path=log_path)
    if rc != 0:
        tail = "\n".join(output[-10:])
        raise EnvironmentError(f"Package removal failed (exit {rc}): {tail}", code="UNINSTALL_FAILED")


def update_packages(
    *,
    env_type: str,
    prefix: Path,
    python_exe: Path,
    packages: Sequence[str],
    channels: Sequence[str] = (),
    offline: bool = False,
    allow_system_mutation: bool = False,
    env: Optional[Mapping[str, str]] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Update packages in target environment."""
    specs = [str(p).strip() for p in packages if str(p).strip()]
    if not specs:
        return
    info = query_interpreter(python_exe, env=dict(env) if env is not None else None)
    _ensure_system_allowed(env_type, allow_system_mutation, bool(info.get("pep668")))

    if env_type in {"venv", "system"}:
        uv_exe = require_tool("uv")
        argv = [uv_exe, "pip", "install", "--upgrade", "--python", str(python_exe)]
        if offline:
            argv.append("--offline")
        argv.extend(specs)
    elif env_type == "conda":
        conda_exe = require_tool("conda")
        argv = [conda_exe, "update", "--prefix", str(prefix), "-y"]
        if offline:
            argv.append("--offline")
        for ch in channels:
            argv.extend(["-c", ch])
        argv.extend(specs)
    else:
        raise ValueError(f"Unsupported environment type: {env_type!r}")

    rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name="update", log_path=log_path)
    if rc != 0:
        tail = "\n".join(output[-10:])
        raise EnvironmentError(f"Package update failed (exit {rc}): {tail}", code="UPDATE_FAILED")


def check_dependency_graph(
    *,
    env_type: str,
    prefix: Path,
    python_exe: Path,
    env: Optional[Mapping[str, str]] = None,
) -> tuple[bool, str]:
    """Run native dependency graph check (`uv pip check` or `conda run ... pip check`)."""
    if env_type in {"venv", "system"}:
        uv_exe = require_tool("uv")
        argv = [uv_exe, "pip", "check", "--python", str(python_exe)]
    elif env_type == "conda":
        conda_exe = require_tool("conda")
        argv = [conda_exe, "run", "--prefix", str(prefix), "python", "-m", "pip", "check"]
    else:
        raise ValueError(f"Unsupported environment type: {env_type!r}")

    rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name="check")
    return rc == 0, "\n".join(output)
