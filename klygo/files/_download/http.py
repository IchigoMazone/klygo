"""HTTP/HTTPS/FTP download provider."""

from __future__ import annotations

import base64
from pathlib import Path
import re
from typing import Any, Dict, FrozenSet, List, Optional
from urllib.parse import unquote, urlparse

from klygo.files.paths import name as path_name

from ._base import DownloadResource
from ._transfer import stream_url_to_file

_GENERIC_URL_NAMES = {"", "view", "edit", "preview", "open", "uc", "download"}


def filename_from_headers(headers: Any) -> Optional[str]:
    """Extract a sanitized filename from Content-Disposition headers when present."""
    disposition = headers.get("content-disposition") if hasattr(headers, "get") else None
    if not disposition or not isinstance(disposition, str):
        return None
    utf8_match = re.search(r"filename\*\s*=\s*(?:UTF-8|utf-8)''([^;\r\n]+)", disposition)
    if utf8_match:
        candidate = unquote(utf8_match.group(1)).strip().strip('"\'')
    else:
        plain_match = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\r\n]+)', disposition)
        if not plain_match:
            return None
        candidate = (plain_match.group(1) or plain_match.group(2) or "").strip().strip('"\'')
    sanitized = Path(candidate).name
    return sanitized if sanitized and sanitized not in {".", ".."} else None


def resolve_remote_filename(initial_url: str, response: Any, fallback: str = "downloaded_file") -> str:
    """Determine output filename from response headers, redirected URL, or initial URL."""
    header_name = filename_from_headers(getattr(response, "headers", None))
    if header_name:
        return header_name
    final_url = getattr(response, "geturl", lambda: None)()
    for candidate_url in (final_url, initial_url):
        if not candidate_url:
            continue
        parsed_path = urlparse(candidate_url).path
        candidate = path_name(parsed_path) if parsed_path else ""
        if candidate and candidate.lower() not in _GENERIC_URL_NAMES:
            return candidate
    return fallback


def build_auth_headers(auth: Any) -> Dict[str, str]:
    """Convert string token or ``(username, password)`` tuple to HTTP auth headers."""
    if auth is None:
        return {}
    if isinstance(auth, str) and auth.strip():
        return {"Authorization": f"Bearer {auth.strip()}"}
    if isinstance(auth, (tuple, list)) and len(auth) == 2:
        token = base64.b64encode(f"{auth[0]}:{auth[1]}".encode("utf-8")).decode("ascii")
        return {"Authorization": f"Basic {token}"}
    return {}


class HTTPProvider:
    name = "http"
    capabilities: FrozenSet[str] = frozenset({"file", "archive", "resume"})

    def matches(self, source: str) -> bool:
        return source.startswith(("http://", "https://", "ftp://"))

    def resolve(self, source: str, **kwargs: Any) -> DownloadResource:
        parsed = urlparse(source)
        candidate = path_name(parsed.path) if parsed.path else ""
        if candidate.lower() in _GENERIC_URL_NAMES:
            candidate = "downloaded_file"
        return DownloadResource(
            provider=self.name,
            source=source,
            resource_type="file",
            filename=candidate,
        )

    def info(self, resource: DownloadResource, **kwargs: Any) -> Dict[str, Any]:
        return {"provider": self.name, "source": resource.source, "filename": resource.filename}

    def list_files(self, resource: DownloadResource, **kwargs: Any) -> List[Dict[str, Any]]:
        return [{"path": resource.filename or "downloaded_file", "url": resource.source}]

    def download_file(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        headers = dict(build_auth_headers(kwargs.get("auth")))
        if kwargs.get("headers"):
            headers.update(kwargs["headers"])
        target = destination if destination.suffix else (destination / (resource.filename or "downloaded_file"))
        overwrite = bool(kwargs.get("overwrite", False))
        if not overwrite and target.exists():
            raise FileExistsError(f"File already exists: {target}. Use overwrite=True to replace it.")
        return stream_url_to_file(
            resource.source,
            target,
            headers=headers,
            timeout=float(kwargs.get("timeout", 60.0)),
            retries=int(kwargs.get("retries", 0)),
            chunk_size=int(kwargs.get("chunk_size", 1024 * 1024)),
            resume=bool(kwargs.get("resume", True)),
            overwrite=overwrite,
            expected_size=kwargs.get("expected_size"),
            checksum=kwargs.get("checksum"),
            algorithm=str(kwargs.get("algorithm", "sha256")),
            verify_tls=bool(kwargs.get("verify_tls", True)),
            sleep_fn=kwargs.get("sleep_fn") or (lambda s: None),
            resolve_destination=(
                lambda resp: destination / resolve_remote_filename(resource.source, resp, resource.filename or "downloaded_file")
                if destination.is_dir() or not destination.suffix
                else destination
            ),
        )

    def download_archive(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        return self.download_file(resource, destination, **kwargs)
