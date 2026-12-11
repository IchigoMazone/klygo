"""Google Drive download provider (public links, gdown, and Drive API)."""

from __future__ import annotations

import io
from pathlib import Path
import re
import urllib.request
from typing import Any, Dict, FrozenSet, List, Optional, Set
from urllib.parse import parse_qs, urlencode, urlparse

from ._base import DownloadResource
from ._integrity import safe_relative_destination
from ._transfer import download_many, stream_url_to_file
from .http import resolve_remote_filename

_GDRIVE_HOSTS = {"drive.google.com", "drive.usercontent.google.com", "docs.google.com"}
_WORKSPACE_EXPORT_MIME = {
    "application/vnd.google-apps.document": {
        "docx": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
        "pdf": ("application/pdf", ".pdf"),
        "txt": ("text/plain", ".txt"),
    },
    "application/vnd.google-apps.spreadsheet": {
        "xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
        "csv": ("text/csv", ".csv"),
        "pdf": ("application/pdf", ".pdf"),
    },
    "application/vnd.google-apps.presentation": {
        "pptx": ("application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx"),
        "pdf": ("application/pdf", ".pdf"),
    },
}


def extract_gdrive_id(url: str) -> tuple[Optional[str], str]:
    """Return ``(id, resource_type)`` from a Google Drive file or folder URL."""
    parsed = urlparse(url)
    if parsed.netloc.lower() not in _GDRIVE_HOSTS:
        return None, "file"
    folder_match = re.search(r"/drive/(?:u/\d+/)?folders/([a-zA-Z0-9_-]+)", parsed.path)
    if folder_match:
        return folder_match.group(1), "directory"
    file_match = re.search(r"/file/d/([a-zA-Z0-9_-]+)", parsed.path)
    if file_match:
        return file_match.group(1), "file"
    query_ids = parse_qs(parsed.query).get("id")
    if query_ids:
        return query_ids[0], "file"
    return None, "file"


def _extract_confirm_url(html_text: str, file_id: str) -> Optional[str]:
    action_match = re.search(
        r'<form[^>]+id=["\']download-form["\'][^>]+action=["\']([^"\']+)["\']',
        html_text,
        re.I,
    )
    if action_match:
        action_url = action_match.group(1).replace("&amp;", "&")
        inputs = dict(
            re.findall(
                r'<input[^>]+type=["\']hidden["\'][^>]+name=["\']([^"\']+)["\'][^>]+value=["\']([^"\']*)["\']',
                html_text,
                re.I,
            )
        )
        if inputs:
            sep = "&" if "?" in action_url else "?"
            return f"{action_url}{sep}{urlencode(inputs)}"
        return action_url
    confirm_match = re.search(r"confirm=([0-9A-Za-z_-]+)", html_text)
    if confirm_match:
        return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm={confirm_match.group(1)}"
    return None


class GoogleDriveProvider:
    name = "gdrive"
    capabilities: FrozenSet[str] = frozenset({"file", "directory", "auth"})

    def matches(self, source: str) -> bool:
        parsed = urlparse(source)
        return parsed.scheme in ("http", "https") and parsed.netloc.lower() in _GDRIVE_HOSTS

    def resolve(self, source: str, **kwargs: Any) -> DownloadResource:
        resource_id, resource_type = extract_gdrive_id(source)
        return DownloadResource(
            provider=self.name,
            source=source,
            resource_type=resource_type,
            resource_id=resource_id,
            filename=resource_id or "gdrive_download",
        )

    def info(self, resource: DownloadResource, **kwargs: Any) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "id": resource.resource_id,
            "resource_type": resource.resource_type,
        }

    def list_files(self, resource: DownloadResource, **kwargs: Any) -> List[Dict[str, Any]]:
        auth = kwargs.get("auth")
        if auth is None or resource.resource_type != "directory":
            return [{"id": resource.resource_id, "path": resource.filename or "gdrive_download"}]
        service = self._build_service(auth)
        entries: List[Dict[str, Any]] = []
        self._walk_folder(
            service,
            resource.resource_id or "",
            "",
            entries,
            recursive=bool(kwargs.get("recursive", True)),
            visited=set(),
        )
        return entries

    @staticmethod
    def _build_service(auth: Any) -> Any:
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise ImportError(
                "Authenticated Google Drive downloads require google-api-python-client and google-auth. "
                "Install klygo[download-gdrive-auth]."
            ) from exc
        return build("drive", "v3", credentials=auth, cache_discovery=False)

    def _walk_folder(
        self,
        service: Any,
        folder_id: str,
        rel_prefix: str,
        entries: List[Dict[str, Any]],
        *,
        recursive: bool,
        visited: Set[str],
    ) -> None:
        if folder_id in visited:
            return
        visited.add(folder_id)
        page_token: Optional[str] = None
        seen_names: Dict[str, int] = {}
        while True:
            resp = (
                service.files()
                .list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    fields="nextPageToken, files(id, name, mimeType, size, shortcutDetails)",
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                item_name = item["name"]
                lower_key = item_name.lower()
                if lower_key in seen_names:
                    seen_names[lower_key] += 1
                    item_name = f"{item_name}_{seen_names[lower_key]}"
                else:
                    seen_names[lower_key] = 0

                rel_path = f"{rel_prefix}/{item_name}" if rel_prefix else item_name
                mime = item.get("mimeType", "")
                if mime == "application/vnd.google-apps.shortcut":
                    details = item.get("shortcutDetails") or {}
                    target_id = details.get("targetId")
                    target_mime = details.get("targetMimeType", "")
                    if target_mime == "application/vnd.google-apps.folder":
                        if recursive and target_id:
                            self._walk_folder(service, target_id, rel_path, entries, recursive=recursive, visited=visited)
                    elif target_id:
                        entries.append({"id": target_id, "path": rel_path, "mimeType": target_mime})
                elif mime == "application/vnd.google-apps.folder":
                    entries.append({"id": item["id"], "path": rel_path, "is_dir": True})
                    if recursive:
                        self._walk_folder(service, item["id"], rel_path, entries, recursive=recursive, visited=visited)
                else:
                    entries.append({"id": item["id"], "path": rel_path, "mimeType": mime, "size": item.get("size")})
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    def download_file(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        auth = kwargs.get("auth")
        if resource.resource_type == "directory":
            return self._download_folder(resource, destination, **kwargs)
        if auth is not None and resource.resource_id:
            return self._download_authenticated_file(resource.resource_id, destination, **kwargs)

        if not resource.resource_id:
            raise ValueError(f"Could not extract Google Drive file ID from {resource.source!r}")

        direct_url = f"https://drive.google.com/uc?export=download&id={resource.resource_id}&confirm=t"
        headers = dict(kwargs.get("headers") or {})
        timeout = float(kwargs.get("timeout", 60.0))

        def _handle_gdrive_download(url_to_fetch: str, allow_confirm_retry: bool) -> Path:
            try:
                return stream_url_to_file(
                    url_to_fetch,
                    destination / (resource.resource_id or "gdrive_file"),
                    headers=headers,
                    timeout=timeout,
                    retries=int(kwargs.get("retries", 0)),
                    chunk_size=int(kwargs.get("chunk_size", 1024 * 1024)),
                    resume=False,
                    overwrite=bool(kwargs.get("overwrite", False)),
                    expected_size=kwargs.get("expected_size"),
                    checksum=kwargs.get("checksum"),
                    algorithm=str(kwargs.get("algorithm", "sha256")),
                    resolve_destination=lambda resp: _validate_and_resolve(resp, url_to_fetch, allow_confirm_retry),
                )
            except _RetryConfirmUrl as retry_exc:
                return _handle_gdrive_download(retry_exc.url, False)

        class _RetryConfirmUrl(Exception):
            def __init__(self, url: str) -> None:
                self.url = url

        def _validate_and_resolve(resp: Any, url_to_fetch: str, allow_confirm_retry: bool) -> Path:
            ctype = (resp.headers.get("content-type") or "").lower() if getattr(resp, "headers", None) else ""
            if "text/html" in ctype:
                html = resp.read().decode("utf-8", errors="replace")
                if allow_confirm_retry:
                    confirmed = _extract_confirm_url(html, resource.resource_id or "")
                    if confirmed:
                        raise _RetryConfirmUrl(confirmed)
                raise OSError("Google Drive returned an HTML page instead of the requested file.")
            return destination / resolve_remote_filename(
                url_to_fetch, resp, resource.resource_id or "gdrive_file"
            )

        return _handle_gdrive_download(direct_url, True)

    def _download_authenticated_file(
        self,
        file_id: str,
        destination: Path,
        *,
        rel_path: Optional[str] = None,
        mime_type: Optional[str] = None,
        **kwargs: Any,
    ) -> Path:
        from googleapiclient.http import MediaIoBaseDownload

        service = self._build_service(kwargs["auth"])
        meta = (
            service.files()
            .get(fileId=file_id, fields="id, name, mimeType", supportsAllDrives=True)
            .execute()
        )
        item_name = rel_path or meta["name"]
        actual_mime = mime_type or meta.get("mimeType", "")
        export_formats = kwargs.get("export_formats") or {}

        if actual_mime in _WORKSPACE_EXPORT_MIME:
            family = actual_mime.rsplit(".", 1)[-1]
            fmt_map = _WORKSPACE_EXPORT_MIME[actual_mime]
            chosen_ext = export_formats.get(family) or next(iter(fmt_map))
            export_mime, suffix = fmt_map[chosen_ext]
            if not item_name.lower().endswith(suffix):
                item_name += suffix
            request = service.files().export_media(fileId=file_id, mimeType=export_mime)
        else:
            request = service.files().get_media(fileId=file_id, supportsAllDrives=True)

        target = safe_relative_destination(destination, item_name)
        if target.exists() and not kwargs.get("overwrite", False):
            raise FileExistsError(f"File already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as out:
            downloader = MediaIoBaseDownload(out, request, chunksize=int(kwargs.get("chunk_size", 1024 * 1024)))
            done = False
            while not done:
                _status, done = downloader.next_chunk()
        return target

    def _download_folder(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        auth = kwargs.get("auth")
        if auth is not None:
            entries = self.list_files(resource, **kwargs)
            destination.mkdir(parents=True, exist_ok=True)
            tasks = []
            for entry in entries:
                if entry.get("is_dir"):
                    safe_relative_destination(destination, entry["path"]).mkdir(parents=True, exist_ok=True)
                else:
                    tasks.append(
                        lambda e=entry: self._download_authenticated_file(
                            e["id"],
                            destination,
                            rel_path=e["path"],
                            mime_type=e.get("mimeType"),
                            **kwargs,
                        )
                    )
            download_many(tasks, workers=int(kwargs.get("workers", 4)))
            return destination

        try:
            import gdown
        except ImportError as exc:
            raise ImportError(
                "Public Google Drive folder downloads require 'gdown' or authenticated 'auth' credentials. "
                "Install klygo[download-gdrive]."
            ) from exc
        destination.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(
            url=resource.source,
            output=str(destination),
            quiet=not kwargs.get("verbose", True),
        )
        return destination

    def download_archive(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        return self.download_file(resource, destination, **kwargs)
