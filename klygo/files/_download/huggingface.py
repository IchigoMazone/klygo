"""Hugging Face Hub download provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, FrozenSet, List
from urllib.parse import urlparse

from ._base import DownloadResource


class HuggingFaceProvider:
    name = "huggingface"
    capabilities: FrozenSet[str] = frozenset({"file", "directory", "repository", "auth"})

    def matches(self, source: str) -> bool:
        if source.startswith("hf://"):
            return True
        parsed = urlparse(source)
        return parsed.scheme in ("http", "https") and parsed.netloc.lower() in {"huggingface.co", "www.huggingface.co"}

    def resolve(self, source: str, **kwargs: Any) -> DownloadResource:
        repo_type = kwargs.get("repo_type", "model")
        revision = kwargs.get("revision")
        if source.startswith("hf://"):
            raw = source[len("hf://") :].strip("/")
            parts = raw.split("/")
            if parts[0] in ("datasets", "spaces"):
                repo_type = parts[0].rstrip("s")
                parts = parts[1:]
            repo_id = "/".join(parts[:2])
            subpath = "/".join(parts[2:]) if len(parts) > 2 else None
        elif source.startswith(("http://", "https://")):
            parts = [p for p in urlparse(source).path.strip("/").split("/") if p]
            if parts and parts[0] in ("datasets", "spaces"):
                repo_type = parts[0].rstrip("s")
                parts = parts[1:]
            repo_id = "/".join(parts[:2])
            subpath = None
            if len(parts) > 3 and parts[2] in ("blob", "resolve", "tree"):
                if revision is None:
                    revision = parts[3]
                if len(parts) > 4:
                    subpath = "/".join(parts[4:])
        else:
            repo_id = source.strip("/")
            subpath = kwargs.get("filename")

        return DownloadResource(
            provider=self.name,
            source=source,
            resource_type="file" if subpath and kwargs.get("filename") else "repository",
            resource_id=repo_id,
            filename=Path(subpath).name if subpath else repo_id.replace("/", "_"),
            revision=revision,
            subpath=subpath,
            repo_type=repo_type,
        )

    @staticmethod
    def _import_hf():
        try:
            import huggingface_hub
        except ImportError as exc:
            raise ImportError(
                "Hugging Face downloads require 'huggingface-hub'. Install klygo[download-huggingface]."
            ) from exc
        return huggingface_hub

    def info(self, resource: DownloadResource, **kwargs: Any) -> Dict[str, Any]:
        hf = self._import_hf()
        api = hf.HfApi(token=kwargs.get("auth"))
        repo_info = api.repo_info(
            repo_id=resource.resource_id,
            repo_type=resource.repo_type,
            revision=resource.revision,
        )
        return {"provider": self.name, "repo_id": resource.resource_id, "sha": getattr(repo_info, "sha", None)}

    def list_files(self, resource: DownloadResource, **kwargs: Any) -> List[Dict[str, Any]]:
        hf = self._import_hf()
        api = hf.HfApi(token=kwargs.get("auth"))
        files = api.list_repo_files(
            repo_id=resource.resource_id,
            repo_type=resource.repo_type,
            revision=resource.revision,
        )
        return [{"path": f} for f in files]

    def download_file(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        hf = self._import_hf()
        destination.mkdir(parents=True, exist_ok=True)
        if resource.subpath and resource.resource_type == "file":
            out = hf.hf_hub_download(
                repo_id=resource.resource_id,
                filename=resource.subpath,
                repo_type=resource.repo_type,
                revision=resource.revision,
                token=kwargs.get("auth"),
                local_dir=str(destination),
            )
            return Path(out)
        out = hf.snapshot_download(
            repo_id=resource.resource_id,
            repo_type=resource.repo_type,
            revision=resource.revision,
            allow_patterns=kwargs.get("allow_patterns"),
            ignore_patterns=kwargs.get("ignore_patterns"),
            token=kwargs.get("auth"),
            local_dir=str(destination),
            max_workers=int(kwargs.get("workers", 4)),
        )
        return Path(out)

    def download_archive(self, resource: DownloadResource, destination: Path, **kwargs: Any) -> Path:
        return self.download_file(resource, destination, **kwargs)
