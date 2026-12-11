"""Internal download provider registry and transfer infrastructure."""

from ._base import DownloadProvider, DownloadResource, DownloadState
from ._registry import get_provider

__all__ = ["DownloadProvider", "DownloadResource", "DownloadState", "get_provider"]
