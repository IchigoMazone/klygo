"""Shared HTTP streaming, partial resume, retry, and concurrent file transfer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import ssl
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional

from ._integrity import verify_downloaded_file


def redact_url(url: str) -> str:
    """Strip query credentials/tokens from URLs before logging."""
    if "?" not in url:
        return url
    base, _query = url.split("?", 1)
    return f"{base}?<redacted>"


def _parse_content_length(headers: Any) -> Optional[int]:
    if not headers or not hasattr(headers, "get"):
        return None
    raw = headers.get("content-length")
    if raw is None:
        return None
    try:
        val = int(str(raw).strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def stream_url_to_file(
    url: str,
    target: Path,
    *,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 60.0,
    retries: int = 0,
    chunk_size: int = 1024 * 1024,
    resume: bool = True,
    overwrite: bool = False,
    expected_size: Optional[int] = None,
    checksum: Optional[str] = None,
    algorithm: str = "sha256",
    verify_tls: bool = True,
    resolve_destination: Optional[Callable[[Any], Path]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Download ``url`` into a staged file with optional resume and verification."""
    target.parent.mkdir(parents=True, exist_ok=True)
    req_headers = {"User-Agent": "klygo/2.1"}
    if headers:
        req_headers.update(headers)

    ssl_ctx = None if verify_tls else ssl._create_unverified_context()
    last_error: Optional[BaseException] = None

    for attempt in range(retries + 1):
        partial_path = target.parent / f".{target.name}.part"
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{target.name}.",
            suffix=".tmp",
            dir=str(target.parent),
        )
        os.close(fd)
        temp_path = Path(temp_name)
        final_dest = target

        try:
            attempt_headers = dict(req_headers)
            existing_bytes = partial_path.stat().st_size if (resume and partial_path.is_file()) else 0
            if existing_bytes > 0:
                attempt_headers["Range"] = f"bytes={existing_bytes}-"

            req = urllib.request.Request(url, headers=attempt_headers)
            open_kwargs: Dict[str, Any] = {"timeout": timeout}
            if ssl_ctx is not None:
                open_kwargs["context"] = ssl_ctx

            with urllib.request.urlopen(req, **open_kwargs) as response:
                if resolve_destination is not None:
                    final_dest = resolve_destination(response)
                    if final_dest.exists() and not overwrite:
                        raise FileExistsError(
                            f"File already exists: {final_dest}. Use overwrite=True to replace it."
                        )

                status = getattr(response, "status", 200)
                content_length = _parse_content_length(getattr(response, "headers", None))
                resuming_now = existing_bytes > 0 and status == 206

                if resuming_now:
                    os.replace(partial_path, temp_path)
                    mode = "ab"
                    expected_len = (existing_bytes + content_length) if content_length is not None else expected_size
                else:
                    mode = "wb"
                    expected_len = content_length if content_length is not None else expected_size

                with temp_path.open(mode) as out:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)

                verify_downloaded_file(
                    temp_path,
                    expected_size=expected_len,
                    checksum=checksum,
                    algorithm=algorithm,
                )

            if final_dest.exists() and not overwrite:
                raise FileExistsError(
                    f"File already exists: {final_dest}. Use overwrite=True to replace it."
                )
            os.replace(temp_path, final_dest)
            if partial_path.is_file():
                partial_path.unlink(missing_ok=True)
            return final_dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if resume and attempt < retries and temp_path.is_file() and temp_path.stat().st_size > 0:
                try:
                    os.replace(temp_path, partial_path)
                except OSError:
                    temp_path.unlink(missing_ok=True)
            else:
                if temp_path.is_file():
                    temp_path.unlink(missing_ok=True)
                if partial_path.is_file():
                    partial_path.unlink(missing_ok=True)
            if attempt >= retries:
                raise
            sleep_fn(min(0.5 * (2**attempt), 4.0))
        except Exception:
            if temp_path.is_file():
                temp_path.unlink(missing_ok=True)
            raise

    assert last_error is not None
    raise last_error


def download_many(
    tasks: Iterable[Callable[[], Path]],
    *,
    workers: int = 4,
) -> List[Path]:
    """Execute bounded concurrent file transfer tasks."""
    task_list = list(tasks)
    if not task_list:
        return []
    if workers <= 1 or len(task_list) == 1:
        return [fn() for fn in task_list]

    results: List[Path] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fn) for fn in task_list]
        for fut in as_completed(futures):
            results.append(fut.result())
    return results
