"""Environment resolution and validation for ``klygo.models.load``."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import re
import sys
import sysconfig
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from klygo import environments
from klygo.environments._profiles import get_profile, list_profiles
from klygo.environments.base import Environment

_PROFILE_ALIASES = {
    "ultralytics": "ultralytics",
    "torch": "torch",
    "pytorch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "huggingface": "transformers",
    "hugging face": "transformers",
    "florence2": "florence2",
    "florence-2": "florence2",
    "locate-anything": "locate-anything",
    "keras": "keras",
    "keras-hub": "keras-hub",
    "keras_hub": "keras-hub",
    "keras-cv": "keras-cv",
    "keras_cv": "keras-cv",
    "rfdetr": "rfdetr",
    "rf-detr": "rfdetr",
    "tensorflow": "tensorflow",
    "paddle": "paddle",
    "paddledetection": "paddle",
    "paddledet": "paddle",
    "detectron2": "detectron2",
    "mmdet": "mmdet",
    "mmdetection": "mmdet",
    "super-gradients": "super-gradients",
    "super_gradients": "super-gradients",
    "supergradients": "super-gradients",
}

_IMPORT_NAME_OVERRIDES = {
    "keras-hub": "keras_hub",
    "keras-cv": "keras_cv",
    "super-gradients": "super_gradients",
    "paddlepaddle": "paddle",
    "pytorch": "torch",
}

_DEP_RE = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?(.*)$")


def resolve_environment_profile(
    entry: Optional[Mapping[str, Any]],
    source_id: Any = None,
) -> Optional[str]:
    """Resolve the centralized environment profile name for a model entry."""
    available = set(list_profiles())
    if entry is not None and "environment_profile" in entry:
        explicit = entry.get("environment_profile")
        if explicit is None:
            return None
        if isinstance(explicit, str) and explicit.strip():
            profile_name = _PROFILE_ALIASES.get(explicit.strip().lower(), explicit.strip())
            return profile_name if profile_name in available else explicit.strip()

    details = (entry.get("details") or {}) if entry is not None else {}
    model_id = str((entry or {}).get("model_id") or source_id or "").lower()
    class_path = str((entry or {}).get("class") or "").lower()
    library = str(details.get("library") or "").strip().lower()
    backend = str(details.get("backend") or (entry or {}).get("backend") or "").strip().lower()

    if "locate-anything" in model_id or "locate_anything" in model_id or "locateanything" in class_path:
        return "locate-anything"
    if "florence" in model_id or "florence2" in class_path:
        return "florence2"
    if library in _PROFILE_ALIASES:
        return _PROFILE_ALIASES[library]
    if "keras_hub" in class_path or "kerashub" in class_path or model_id.startswith("keras-hub/"):
        return "keras-hub"
    if "keras_cv" in class_path or "kerascv" in class_path or model_id.startswith("keras-cv/"):
        return "keras-cv"
    if backend in _PROFILE_ALIASES:
        return _PROFILE_ALIASES[backend]
    return None


def _paths_match(left: Path, right: Path) -> bool:
    try:
        if left.exists() and right.exists():
            return os.path.samefile(left, right)
    except OSError:
        pass
    return str(left.expanduser().resolve()).lower() == str(right.expanduser().resolve()).lower()


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    core = version_str.split("+", 1)[0]
    parts = []
    for token in re.split(r"[.\-a-zA-Z_]+", core):
        if token.isdigit():
            parts.append(int(token))
        elif token:
            break
    return tuple(parts)


def _check_specifier(installed: str, spec_clause: str) -> bool:
    spec_clause = spec_clause.strip()
    if not spec_clause:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        return Version(installed.split("+", 1)[0]) in SpecifierSet(spec_clause)
    except Exception:
        pass

    inst_v = _parse_version_tuple(installed)
    for part in spec_clause.split(","):
        part = part.strip()
        if not part:
            continue
        match = re.match(r"^(==|!=|>=|<=|>|<)\s*(.+)$", part)
        if not match:
            continue
        op, target_raw = match.groups()
        tgt_v = _parse_version_tuple(target_raw)
        width = max(len(inst_v), len(tgt_v))
        lhs = inst_v + (0,) * (width - len(inst_v))
        rhs = tgt_v + (0,) * (width - len(tgt_v))
        if op == "==" and lhs != rhs:
            return False
        if op == "!=" and lhs == rhs:
            return False
        if op == ">=" and lhs < rhs:
            return False
        if op == "<=" and lhs > rhs:
            return False
        if op == ">" and lhs <= rhs:
            return False
        if op == "<" and lhs >= rhs:
            return False
    return True


def _validate_profile_dependencies(
    profile_name: str,
    env_obj: Environment,
    *,
    selection_mode: str = "auto",
) -> None:
    if profile_name not in set(list_profiles()):
        return
    spec = get_profile(profile_name)

    required_py = str(spec.get("python") or "").strip()
    locked_py = bool(spec.get("python_locked", False))
    current_py = platform.python_version()
    if required_py:
        if locked_py:
            if not current_py.startswith(required_py):
                raise RuntimeError(
                    f"Model profile '{profile_name}' requires Python {required_py}, "
                    f"but the current interpreter is {current_py}. "
                    f"Create and run a matching environment via klygo.environments instead."
                )
        else:
            req_tuple = _parse_version_tuple(required_py)
            cur_tuple = _parse_version_tuple(current_py)
            if cur_tuple[:2] < (3, 10) or (len(req_tuple) >= 2 and cur_tuple[:2] < req_tuple[:2]):
                raise RuntimeError(
                    f"Model profile '{profile_name}' requires Python >={required_py}, "
                    f"but the current interpreter is {current_py}."
                )

    issues = []
    for raw_dep in spec.get("dependencies") or ():
        match = _DEP_RE.match(str(raw_dep).strip())
        if not match:
            continue
        pkg_name, version_spec = match.groups()
        mod_name = _IMPORT_NAME_OVERRIDES.get(pkg_name.lower(), pkg_name.lower().replace("-", "_"))

        installed_ver: Optional[str] = None
        try:
            installed_ver = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            mod_obj = sys.modules.get(mod_name)
            if mod_obj is not None:
                installed_ver = getattr(mod_obj, "__version__", "0.0.0")
            elif importlib.util.find_spec(mod_name) is not None:
                installed_ver = "0.0.0"

        if installed_ver is None:
            issues.append(f"missing '{raw_dep}'")
        elif version_spec.strip() and installed_ver != "0.0.0":
            if not _check_specifier(installed_ver, version_spec):
                issues.append(f"'{pkg_name}' is {installed_ver}, requires {version_spec.strip()}")

    if issues:
        joined = "; ".join(issues)
        raise RuntimeError(
            f"Current environment '{env_obj.name}' ({sys.executable}) cannot satisfy "
            f"profile '{profile_name}': {joined}. "
            f"Prepare a compatible environment with klygo.environments.install(..., profile='{profile_name}') "
            f"or run your script using that environment's Python executable."
        )


def resolve_and_validate_environment(
    entry: Optional[Mapping[str, Any]],
    *,
    source_id: Any = None,
    env: Any = None,
) -> Dict[str, Any]:
    """Resolve and validate execution environment metadata before model loading."""
    if env is None or env == "local":
        env_obj: Environment = environments.current()
        selection_mode = "local" if env == "local" else "auto"
    elif isinstance(env, Environment):
        env_obj = env
        selection_mode = "explicit"
    elif isinstance(env, str):
        env_obj = environments.get(env)
        selection_mode = "explicit"
    else:
        raise TypeError(
            "env must be None, 'local', a registered environment name, or an Environment instance."
        )

    current_exe = Path(sys.executable)
    if not _paths_match(env_obj.python, current_exe):
        raise RuntimeError(
            f"Cannot load a callable model from non-current interpreter '{env_obj.python}' "
            f"(current interpreter is '{current_exe}'). "
            f"Run your model script in that environment instead: "
            f"subprocess.Popen([str(env.python), 'script.py'], env=env.environ)."
        )

    if selection_mode == "explicit" and env_obj.type != "system":
        report = env_obj.check()
        if not report.get("ok", False):
            raise RuntimeError(
                f"Environment '{env_obj.name}' failed check(): {report.get('issues')}"
            )

    profile_name = resolve_environment_profile(entry, source_id=source_id)
    if profile_name is not None:
        _validate_profile_dependencies(profile_name, env_obj, selection_mode=selection_mode)

    details = (entry.get("details") or {}) if entry is not None else {}
    backend = str(
        details.get("backend")
        or (entry.get("backend") if entry is not None else None)
        or env_obj.backend
    )
    return {
        "name": env_obj.name,
        "type": env_obj.type,
        "backend": backend,
        "python": str(env_obj.python),
        "python_version": platform.python_version(),
        "platform": platform.system(),
        "arch": platform.machine(),
        "abi": sysconfig.get_platform(),
        "klygo_version": importlib.metadata.version("klygo") if importlib.util.find_spec("klygo") else None,
        "profile": profile_name,
        "selection": selection_mode,
    }
