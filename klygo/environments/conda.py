"""CondaEnvironment supporting conda, mamba, and micromamba creators with conda as fixed manager."""

import os
from pathlib import Path
import sys
from typing import Optional

from .base import Environment
from ._native import conda_activation_env, resolve_python_executable
from ._registry import EnvironmentRegistry


class CondaEnvironment(Environment):
    """Conda prefix identified by ``conda-meta/``."""

    env_type = "conda"

    def __init__(
        self,
        *,
        name: str,
        path: Path,
        backend: str = "conda",
        python_exe: Optional[Path] = None,
        root: Optional[Path] = None,
        registry: Optional[EnvironmentRegistry] = None,
    ) -> None:
        resolved = Path(path).expanduser().resolve()
        exe = python_exe or resolve_python_executable(resolved, env_type="conda")
        if exe is None:
            exe = resolved / ("python.exe" if sys.platform == "win32" else "bin/python")
        super().__init__(
            name=name,
            path=resolved,
            backend=backend,
            manager="conda",
            python_exe=exe,
            root=root,
            registry=registry,
        )

    def _activation_environ(self) -> dict[str, str]:
        activated = conda_activation_env(self._path)
        if activated:
            return activated
        bin_dir = str(self._python.parent)
        scripts_dir = str(self._path / "Scripts") if sys.platform == "win32" else bin_dir
        current_path = os.environ.get("PATH", "")
        prefix_path = f"{bin_dir}{os.pathsep}{scripts_dir}" if scripts_dir != bin_dir else bin_dir
        return {
            "CONDA_PREFIX": str(self._path),
            "PATH": f"{prefix_path}{os.pathsep}{current_path}" if current_path else prefix_path,
        }
