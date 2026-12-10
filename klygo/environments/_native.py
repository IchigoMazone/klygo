"""Native tool discovery, prefix inspection, and subprocess adapters."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Optional, Sequence

from ._display import run_logged_command
from ._security import EnvironmentError, ToolNotFoundError, ValidationError


def find_tool(name: str) -> Optional[str]:
    """Locate an executable on PATH without shell interpolation."""
    if name == "venv":
        return sys.executable
    return shutil.which(name)


def require_tool(name: str, *, remediation: Optional[str] = None) -> str:
    """Return an executable path or raise an explicit ToolNotFoundError."""
    found = find_tool(name)
    if not found:
        raise ToolNotFoundError(name, remediation=remediation)
    return found


def tool_version(tool: str) -> Optional[str]:
    """Probe the version string of a native tool."""
    exe = find_tool(tool)
    if not exe:
        return None
    argv = [exe, "-m", "venv", "--help"] if tool == "venv" else [exe, "--version"]
    try:
        proc = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        first = (proc.stdout or "").strip().splitlines()
        return first[0] if first else ""
    except Exception:
        return None


def detect_prefix_type(prefix: Path) -> Optional[str]:
    """Detect environment structure from prefix metadata (never guess from creator name)."""
    resolved = prefix.expanduser().resolve()
    if (resolved / "conda-meta").is_dir():
        return "conda"
    if (resolved / "pyvenv.cfg").is_file():
        return "venv"
    return None


def resolve_python_executable(prefix: Path, *, env_type: str) -> Optional[Path]:
    """Locate and verify the Python executable inside a Venv or Conda prefix."""
    resolved = prefix.expanduser().resolve()
    if env_type == "venv":
        candidates = (
            [resolved / "Scripts" / "python.exe", resolved / "bin" / "python"]
            if sys.platform == "win32"
            else [resolved / "bin" / "python", resolved / "bin" / "python3"]
        )
    elif env_type == "conda":
        candidates = (
            [resolved / "python.exe", resolved / "Scripts" / "python.exe", resolved / "bin" / "python"]
            if sys.platform == "win32"
            else [resolved / "bin" / "python", resolved / "bin" / "python3"]
        )
    else:
        return None

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def is_executable_python(python_exe: Path) -> bool:
    """Verify that ``python_exe`` is runnable."""
    if not python_exe.is_file():
        return False
    try:
        proc = subprocess.run(
            [str(python_exe), "-c", "import sys; print(sys.version_info[:3])"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def query_interpreter(python_exe: Path, *, env: Optional[dict[str, str]] = None) -> dict[str, Any]:
    """Inspect target interpreter version, sysconfig paths, PEP 668 marker, and packages."""
    script = (
        "import importlib.metadata, json, os, sys, sysconfig; "
        "pkgs = sorted({d.metadata.get('Name', d.name): d.version for d in importlib.metadata.distributions() if d.metadata.get('Name') or getattr(d, 'name', None)}.items()); "
        "stdlib = sysconfig.get_path('stdlib'); "
        "pep668 = bool(stdlib and os.path.isfile(os.path.join(stdlib, 'EXTERNALLY-MANAGED'))); "
        "print(json.dumps({"
        "'executable': sys.executable, "
        "'version': '.'.join(map(str, sys.version_info[:3])), "
        "'prefix': sys.prefix, "
        "'base_prefix': sys.base_prefix, "
        "'site_packages': sysconfig.get_path('purelib'), "
        "'pep668': pep668, "
        "'packages': [{'name': k, 'version': v} for k, v in pkgs]"
        "}))"
    )
    proc = subprocess.run(
        [str(python_exe), "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise ValidationError(
            f"Failed to query interpreter {python_exe}: {proc.stderr.strip()}",
            code="INTERPRETER_QUERY_FAILED",
        )
    return json.loads(proc.stdout.strip())


def conda_activation_env(prefix: Path, *, base_env: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Extract Conda activation environment variables via ``conda run`` without mutating parent."""
    conda_exe = find_tool("conda")
    if not conda_exe:
        return {}
    proc = subprocess.run(
        [conda_exe, "run", "--prefix", str(prefix), "python", "-c", "import json, os; print(json.dumps(dict(os.environ)))"],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        return {str(k): str(v) for k, v in json.loads(proc.stdout.strip().splitlines()[-1]).items()}
    except Exception:
        return {}


def create_venv_prefix(
    prefix: Path,
    *,
    creator: str = "uv",
    python: Optional[str] = None,
    inherit: bool = False,
    seed: bool = False,
    offline: bool = False,
    env: Optional[dict[str, str]] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Create a VenvEnvironment prefix using ``uv``, ``venv``, or ``virtualenv``."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if creator == "uv":
        uv_exe = require_tool("uv", remediation="Install uv (https://docs.astral.sh/uv/) or use backend='venv'.")
        argv = [uv_exe, "venv", str(prefix)]
        if python:
            argv.extend(["--python", python])
        if inherit:
            argv.append("--system-site-packages")
        if seed:
            argv.append("--seed")
        if offline:
            argv.append("--offline")
    elif creator == "venv":
        if python and Path(python).is_file():
            py_exe = python
        else:
            py_exe = sys.executable
        argv = [py_exe, "-m", "venv", str(prefix)]
        if not seed:
            argv.append("--without-pip")
        if inherit:
            argv.append("--system-site-packages")
    elif creator == "virtualenv":
        ve_exe = require_tool("virtualenv", remediation="Install virtualenv or use backend='uv'/'venv'.")
        argv = [ve_exe, str(prefix)]
        if python:
            argv.extend(["--python", python])
        if inherit:
            argv.append("--system-site-packages")
    else:
        raise ValueError(f"Unsupported Venv creator: {creator!r}")

    rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name=f"create:{creator}", log_path=log_path)
    if rc != 0:
        tail = "\n".join(output[-10:])
        raise EnvironmentError(
            f"Failed creating venv prefix with {creator} (exit {rc}): {tail}",
            code="CREATE_FAILED",
        )


def create_conda_prefix(
    prefix: Path,
    *,
    creator: str = "conda",
    python: Optional[str] = None,
    channels: Sequence[str] = (),
    offline: bool = False,
    env: Optional[dict[str, str]] = None,
    log_path: Optional[Path] = None,
) -> None:
    """Create a CondaEnvironment prefix using ``conda``, ``mamba``, or ``micromamba``."""
    if creator not in {"conda", "mamba", "micromamba"}:
        raise ValueError(f"Unsupported Conda creator: {creator!r}")
    exe = require_tool(creator)
    argv = [exe, "create", "--prefix", str(prefix), "-y"]
    if offline:
        argv.append("--offline")
    for ch in channels:
        argv.extend(["-c", ch])
    argv.append(f"python={python}" if python else "python")

    rc, output = run_logged_command(argv, env=env, env_name=prefix.name, job_name=f"create:{creator}", log_path=log_path)
    if rc != 0:
        tail = "\n".join(output[-10:])
        raise EnvironmentError(
            f"Failed creating conda prefix with {creator} (exit {rc}): {tail}",
            code="CREATE_FAILED",
        )
