"""SystemEnvironment using an existing Python interpreter without creating or deleting prefixes."""

from pathlib import Path
import sys
from typing import Optional

from .base import Environment
from ._native import detect_prefix_type
from ._registry import EnvironmentRegistry


class SystemEnvironment(Environment):
    """Wrap the active or specified existing Python interpreter with non-ownership policy."""

    env_type = "system"

    def __init__(
        self,
        *,
        name: str = "system",
        python_exe: Optional[Path] = None,
        root: Optional[Path] = None,
        registry: Optional[EnvironmentRegistry] = None,
    ) -> None:
        exe = Path(python_exe or sys.executable)
        prefix = Path(sys.prefix).resolve()
        detected = detect_prefix_type(prefix)
        super().__init__(
            name=name,
            path=prefix,
            backend=detected or "system",
            manager="uv pip",
            python_exe=exe,
            root=root,
            registry=registry,
        )
        self._detected_structure = detected or "system"

    @property
    def detected_structure(self) -> str:
        """Return actual underlying structure (``venv``, ``conda``, or ``system``)."""
        return self._detected_structure
