"""GitHub repository, subdirectory, and file download provider."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request
from typing import Any, Dict, FrozenSet, List, Optional
from urllib.parse import urlparse

from ._base import DownloadResource
from ._integrity import extract_archive_safely, safe_relative_destination
from ._transfer import download_many, stream_url_to_file
from .http import build_auth_headers


class GitHubProvider:
    name = "github"
    capabilities: FrozenSet[str] = frozenset({"file", "directory", "repository", "archive", "auth"})

    def matches(self, source: str) -> bool:
        parsed = urlparse(source)
        return parsed.scheme in ("http", "https") and parsed.netloc.lower() in {"github.com", "www.github.com"}

    def resolve(self, source: str, **kwargs: Any) -> DownloadResource:
        parsed = urlparse(source)
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid GitHub repository URL: {source!r}")
        owner, repo = parts[0], parts[1].removesuffix(".git")
        revision = kwargs.get("revision")
        subpath: Optional[str] = None
        rtype = "repository"

        if len(parts) >= 4 and parts[2] in ("tree", "blob"):
            rtype = "directory" if parts[2] == "tree" else "file"
            if revision is None:
                revision = parts[3]
                if len(parts) > 4:
                    subpath = "/".join(parts[4:])
            else:
                # Revision may contain slashes; strip matching revision prefix when present.
                tail = "/".join(parts[3:])
                if tail == revision:
                    subpath = None
                elif tail.startswith(revision + "/"):
                    subpath = tail[len(revision) + 1 :]
                else:
                    subpath = "/".join(parts[4:]) if len(parts) > 4 else None

        return DownloadResource(
            provider=self.name,
            source=source,
            resource_type=rtype,
            resource_id=f"{owner}/{repo}",
            filename=repo,
            revision=revision or "HEAD",
            subpath=subpath,
            metadata={"owner": owner, "repo": repo},
        )

    def info(self, resource: DownloadResource, **kwargs: Any) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "repo": resource.resource_id,
            "revision": resource.revision,
            "subpath": resource.subpath,
        }

    def list_files(self, resource: DownloadResource, **kwargs: Any) -> List[Dict[str, Any]]:
        owner = resource.metadata["owner"]
        repo = resource.metadata["repo"]
        rev = resource.revision or "HEAD"
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "klygo/2.1"}
        headers.update(build_auth_headers(kwargs.get("auth")))
        if kwargs.get("headers"):
            headers.update(kwargs["headers"])

        url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{rev}?recursive=1"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=float(kwargs.get("timeout", 60.0))) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        sub_prefix = (resource.subpath or "").strip("/")
        files_out: List[Dict[str, Any]] = []
        for entry in payload.get("tree", []):
            if entry.get("type") != "blob":
                continue
            item_path = entry["path"]
            if sub_prefix:
                if item_path != sub_prefix and not item_path.startswith(sub_prefix + "/"):
                    continue
                rel = item_path[len(sub_prefix) + 1 :] if item_path.startswith(sub_prefix + "/") else Path(item_path).name
            else:
                rel = item_path
            files_out.append({
                "path": rel,
                "repo_path": item_path,
                "url": f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{item_path}",
            })
        return files_out

    def download_file(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        owner = resource.metadata["owner"]
        repo = resource.metadata["repo"]
        rev = resource.revision or "HEAD"
        headers = dict(build_auth_headers(kwargs.get("auth")))
        if kwargs.get("headers"):
            headers.update(kwargs["headers"])

        if resource.resource_type == "file" and resource.subpath:
            raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{resource.subpath}"
            target = destination / Path(resource.subpath).name
            return stream_url_to_file(
                raw_url,
                target,
                headers=headers,
                timeout=float(kwargs.get("timeout", 60.0)),
                retries=int(kwargs.get("retries", 0)),
                chunk_size=int(kwargs.get("chunk_size", 1024 * 1024)),
                resume=bool(kwargs.get("resume", True)),
                overwrite=bool(kwargs.get("overwrite", False)),
            )

        entries = self.list_files(resource, **kwargs)
        destination.mkdir(parents=True, exist_ok=True)
        tasks = [
            lambda e=entry: stream_url_to_file(
                e["url"],
                safe_relative_destination(destination, e["path"]),
                headers=headers,
                timeout=float(kwargs.get("timeout", 60.0)),
                retries=int(kwargs.get("retries", 0)),
                chunk_size=int(kwargs.get("chunk_size", 1024 * 1024)),
                resume=bool(kwargs.get("resume", True)),
                overwrite=bool(kwargs.get("overwrite", False)),
            )
            for entry in entries
        ]
        download_many(tasks, workers=int(kwargs.get("workers", 4)))
        return destination

    def download_archive(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        owner = resource.metadata["owner"]
        repo = resource.metadata["repo"]
        rev = resource.revision or "HEAD"
        headers = {"Accept": "application/vnd.github+json"}
        headers.update(build_auth_headers(kwargs.get("auth")))
        if kwargs.get("headers"):
            headers.update(kwargs["headers"])

        archive_url = f"https://api.github.com/repos/{owner}/{repo}/zipball/{rev}"
        archive_path = destination / f"{repo}-{rev.replace('/', '_')}.zip"
        downloaded = stream_url_to_file(
            archive_url,
            archive_path,
            headers=headers,
            timeout=float(kwargs.get("timeout", 60.0)),
            retries=int(kwargs.get("retries", 0)),
            chunk_size=int(kwargs.get("chunk_size", 1024 * 1024)),
            resume=False,
            overwrite=bool(kwargs.get("overwrite", False)),
        )
        if kwargs.get("extract", True):
            return extract_archive_safely(
                downloaded,
                destination,
                overwrite=bool(kwargs.get("overwrite", False)),
                keep_archive=bool(kwargs.get("keep_archive", False)),
            )
        return downloaded
