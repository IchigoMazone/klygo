"""Security, path validation, and credential redaction for klygo.environments."""

from pathlib import Path
import re
from typing import Any, Mapping

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SECRET_KEY_PATTERN = re.compile(
    r"(token|secret|password|passwd|api[_-]?key|auth|credential|private[_-]?key)",
    re.IGNORECASE,
)
_URL_CREDENTIAL_PATTERN = re.compile(r"(https?://)([^/@:\s]+:[^/@\s]+@)")


class EnvironmentError(RuntimeError):
    """Base error for klygo.environments operations."""

    def __init__(self, message: str, *, code: str = "ENV_ERROR", remediation: str | None = None):
        self.code = code
        self.remediation = remediation
        full = f"[{code}] {message}" if code else message
        if remediation:
            full = f"{full} Remediation: {remediation}"
        super().__init__(full)


class ToolNotFoundError(EnvironmentError):
    """Raised when a required creator or package manager executable is missing."""

    def __init__(self, tool: str, *, remediation: str | None = None):
        super().__init__(
            f"Required tool {tool!r} was not found on PATH.",
            code="TOOL_NOT_FOUND",
            remediation=remediation or f"Install {tool!r} and ensure it is available on PATH.",
        )


class SecurityError(EnvironmentError):
    """Raised when a path, name, or policy check fails."""


class ValidationError(EnvironmentError):
    """Raised when preflight or postflight environment validation fails."""


class LockTimeoutError(EnvironmentError):
    """Raised when an environment, registry, or resource lock times out."""


def validate_env_name(name: str) -> str:
    """Validate an environment name against safe identifier rules."""
    if not isinstance(name, str) or not _NAME_PATTERN.match(name):
        raise SecurityError(
            f"Invalid environment name {name!r}; expected alphanumeric start and [A-Za-z0-9._-].",
            code="INVALID_NAME",
        )
    if name in {".", ".."}:
        raise SecurityError("Environment name cannot be '.' or '..'.", code="INVALID_NAME")
    return name


def validate_safe_path(path: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve a path safely without shell interpolation or null-byte injection."""
    text = str(path)
    if "\x00" in text:
        raise SecurityError("Path contains null bytes.", code="INVALID_PATH")
    resolved = Path(text).expanduser().resolve()
    if must_exist and not resolved.exists():
        raise ValidationError(f"Path does not exist: {resolved}", code="PATH_NOT_FOUND")
    return resolved


def ensure_within_root(target: Path, root: Path) -> Path:
    """Ensure ``target`` is inside ``root`` without symlink escape."""
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise SecurityError(
            f"Refusing path outside managed root {resolved_root}: {resolved_target}",
            code="PATH_ESCAPE",
        ) from exc
    return resolved_target


def redact_text(text: str) -> str:
    """Redact credentials from URLs and key=value strings."""
    cleaned = _URL_CREDENTIAL_PATTERN.sub(r"\1***:***@", text)
    return cleaned


def redact_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``mapping`` with secret-like values masked."""
    result: dict[str, Any] = {}
    for key, value in mapping.items():
        key_str = str(key)
        if _SECRET_KEY_PATTERN.search(key_str):
            result[key_str] = "***"
        elif isinstance(value, str):
            result[key_str] = redact_text(value)
        else:
            result[key_str] = value
    return result


def validate_argv(argv: list[str]) -> list[str]:
    """Ensure subprocess arguments are non-empty strings without null bytes."""
    if not argv or not all(isinstance(part, str) and "\x00" not in part for part in argv):
        raise SecurityError("Subprocess arguments must be valid strings without null bytes.", code="INVALID_ARGV")
    return list(argv)
