"""VenvEnvironment supporting venv, virtualenv, and uv creators with uv pip as fixed manager."""

import os
from pathlib import Path
import sys
from typing import Optional

from .base import Environment
from ._native import resolve_python_executable
from ._registry import EnvironmentRegistry


class VenvEnvironment(Environment):
    """Python virtual environment identified by ``pyvenv.cfg``."""

    env_type = "venv"

    def __init__(
        self,
        *,
        name: str,
        path: Path,
        backend: str = "uv",
        python_exe: Optional[Path] = None,
        root: Optional[Path] = None,
        registry: Optional[EnvironmentRegistry] = None,
    ) -> None:
        resolved = Path(path).expanduser().resolve()
        exe = python_exe or resolve_python_executable(resolved, env_type="venv")
        if exe is None:
            exe = resolved / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        super().__init__(
            name=name,
            path=resolved,
            backend=backend,
            manager="uv pip",
            python_exe=exe,
            root=root,
            registry=registry,
        )

    def _activation_environ(self) -> dict[str, str]:
        bin_dir = str(self._python.parent)
        current_path = os.environ.get("PATH", "")
        return {
            "VIRTUAL_ENV": str(self._path),
            "PATH": f"{bin_dir}{os.pathsep}{current_path}" if current_path else bin_dir,
        }
