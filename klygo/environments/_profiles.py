"""Profile loading and resolution from packaged profiles.toml."""

from importlib import resources
from typing import Any

try:
    import tomllib
except ImportError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]


def load_profiles() -> dict[str, dict[str, Any]]:
    """Load packaged environment profiles from ``profiles.toml``."""
    data = resources.files("klygo.environments").joinpath("profiles.toml").read_bytes()
    parsed = tomllib.loads(data.decode("utf-8"))
    profiles = parsed.get("profiles", {})
    return {str(name): dict(spec) for name, spec in profiles.items()}


def get_profile(name: str) -> dict[str, Any]:
    """Return a single profile specification by name."""
    profiles = load_profiles()
    if name not in profiles:
        available = ", ".join(sorted(profiles))
        raise ValueError(f"Unknown environment profile {name!r}. Available: {available}")
    return dict(profiles[name])


def list_profiles() -> list[str]:
    """Return sorted profile names."""
    return sorted(load_profiles())
