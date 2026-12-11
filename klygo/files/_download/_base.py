"""Base types and provider interface for ``klygo.files.download``."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Protocol


class DownloadState(str, Enum):
    RESOLVING = "RESOLVING"
    PREPARING = "PREPARING"
    DOWNLOADING = "DOWNLOADING"
    VERIFYING = "VERIFYING"
    EXTRACTING = "EXTRACTING"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    RETRYING = "RETRYING"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass(frozen=True)
class DownloadResource:
    provider: str
    source: str
    resource_type: str  # "file", "directory", "repository", "archive"
    resource_id: Optional[str] = None
    filename: Optional[str] = None
    revision: Optional[str] = None
    subpath: Optional[str] = None
    repo_type: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class DownloadProvider(Protocol):
    name: str
    capabilities: FrozenSet[str]

    def matches(self, source: str) -> bool: ...

    def resolve(self, source: str, **kwargs: Any) -> DownloadResource: ...

    def info(self, resource: DownloadResource, **kwargs: Any) -> Dict[str, Any]: ...

    def list_files(self, resource: DownloadResource, **kwargs: Any) -> List[Dict[str, Any]]: ...

    def download_file(
        self,
        resource: DownloadResource,
        destination: Path,
        **kwargs: Any,
    ) -> Path: ...

    def download_archive(
        self,
        resource: DownloadResource,
        destination: Path,
        **kwargs: Any,
    ) -> Path: ...
