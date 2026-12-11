"""Download provider registry and auto-detection."""

from __future__ import annotations

from typing import Dict

from ._base import DownloadProvider
from .gdrive import GoogleDriveProvider
from .github import GitHubProvider
from .http import HTTPProvider
from .huggingface import HuggingFaceProvider
from .local import LocalProvider

_PROVIDERS: Dict[str, DownloadProvider] = {
    "gdrive": GoogleDriveProvider(),
    "github": GitHubProvider(),
    "huggingface": HuggingFaceProvider(),
    "http": HTTPProvider(),
    "local": LocalProvider(),
}

_PROVIDER_ALIASES = {
    "gdrive": "gdrive",
    "google_drive": "gdrive",
    "google-drive": "gdrive",
    "github": "github",
    "hf": "huggingface",
    "huggingface": "huggingface",
    "http": "http",
    "https": "http",
    "ftp": "http",
    "local": "local",
}


def get_provider(source: str, backend: str = "auto") -> DownloadProvider:
    """Select the appropriate :class:`DownloadProvider` for ``source`` and ``backend``."""
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("backend must be a non-empty string.")
    token = backend.strip().lower()
    if token != "auto":
        canonical = _PROVIDER_ALIASES.get(token)
        if canonical is None or canonical not in _PROVIDERS:
            supported = ", ".join(["auto", *sorted(_PROVIDERS)])
            raise ValueError(f"Unsupported download backend {backend!r}. Supported: {supported}")
        return _PROVIDERS[canonical]

    for key in ("gdrive", "github", "huggingface", "http", "local"):
        provider = _PROVIDERS[key]
        if provider.matches(source):
            return provider
    return _PROVIDERS["local"]
