"""Local and mounted filesystem download provider."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, FrozenSet, List

from klygo import archive
from klygo.files.filesystem import copy, exists, is_dir, is_file, mkdir, sync
from klygo.files.paths import from_uri, name as path_name, path as to_path

from ._base import DownloadResource
from ._integrity import verify_downloaded_file


class LocalProvider:
    name = "local"
    capabilities: FrozenSet[str] = frozenset({"file", "directory", "archive"})

    def matches(self, source: str) -> bool:
        return source.startswith("file://") or not source.startswith(("http://", "https://", "ftp://", "hf://"))

    def resolve(self, source: str, **kwargs: Any) -> DownloadResource:
        local_path = from_uri(source) if source.startswith("file://") else to_path(source)
        if not exists(local_path):
            raise FileNotFoundError(f"Source does not exist: {local_path}")
        rtype = "directory" if is_dir(local_path) else "file"
        return DownloadResource(
            provider=self.name,
            source=str(local_path),
            resource_type=rtype,
            filename=path_name(local_path),
            metadata={"path": local_path},
        )

    def info(self, resource: DownloadResource, **kwargs: Any) -> Dict[str, Any]:
        p: Path = resource.metadata["path"]
        return {"provider": self.name, "path": str(p), "resource_type": resource.resource_type}

    def list_files(self, resource: DownloadResource, **kwargs: Any) -> List[Dict[str, Any]]:
        p: Path = resource.metadata["path"]
        if is_file(p):
            return [{"path": p.name, "size": p.stat().st_size}]
        return [
            {"path": str(item.relative_to(p)), "size": item.stat().st_size}
            for item in sorted(p.rglob("*"))
            if item.is_file()
        ]

    def download_file(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        src: Path = resource.metadata["path"]
        overwrite = bool(kwargs.get("overwrite", False))
        if is_dir(src):
            if not kwargs.get("allow_directory", False):
                raise ValueError(
                    f"Source is a directory, not a file: {src}. "
                    "Pass backend='local' or mode='direct' to copy a directory tree."
                )
            mkdir(destination, parents=True, exist_ok=True)
            sync(src, destination, overwrite=overwrite)
            return destination

        verify_downloaded_file(
            src,
            expected_size=kwargs.get("expected_size"),
            checksum=kwargs.get("checksum"),
            algorithm=str(kwargs.get("algorithm", "sha256")),
        )
        mkdir(destination, parents=True, exist_ok=True)
        target = destination / src.name
        if target.exists() and not overwrite:
            raise FileExistsError(f"File already exists: {target}. Use overwrite=True to replace it.")
        copy(src, target, overwrite=overwrite)
        return target

    def download_archive(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        src: Path = resource.metadata["path"]
        mkdir(destination, parents=True, exist_ok=True)
        if is_dir(src):
            archive_target = destination / f"{src.name}.zip"
            archive.compress(src, archive_target, overwrite=bool(kwargs.get("overwrite", False)), verbose=False)
            return archive_target
        return self.download_file(resource, destination, **kwargs)
