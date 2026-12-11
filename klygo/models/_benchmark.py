"""Single-model compatibility cases and resumable result storage."""

from collections import Counter
from collections.abc import Sequence, Iterator
from contextvars import ContextVar
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import itertools
import platform
import random
import sys
import tempfile
import time
import uuid

import numpy as np
from PIL import Image

from klygo import archive, files, media, preprocessing, validators
from . import utils
from ._benchmark_logging import _Progress, _capture, _validate_logging
from .detection.results import Detections

MODULES = (
    "loading",
    "modes",
    "sources",
    "batching",
    "scheduling",
    "sampling",
    "prompts",
    "outputs",
    "preprocessing",
    "state",
    "device_map",
    "cleanup",
)
_REUSE = {"PASS", "EXPECTED_ERROR", "SKIP"}
_COMPAT_DATA_URL = (
    "https://github.com/user-attachments/files/35941735/klygo-compatibility-inputs.zip"
)
_COMPAT_DATA_CACHE = "."
_COMPAT_LAST_DIR = None


def _is_uuid4_name(name):
    try:
        parsed = uuid.UUID(name)
    except ValueError:
        return False
    return parsed.version == 4 and str(parsed) == name.lower()


def _compatibility_cache_valid(images_dir, video_file):
    if not files.is_dir(images_dir) or not files.is_file(video_file):
        return False
    try:
        _images(images_dir)
        _video(video_file)
    except Exception:
        return False
    return True


def _default_compatibility_inputs(*, cache=True, cache_dir=None, verbose=True, emit=None):
    """Ensure the default compatibility images and video exist and are readable."""
    global _COMPAT_LAST_DIR
    started = time.monotonic()
    dataset = _COMPAT_DATA_URL.rsplit("/", 1)[-1]
    validators.validate_type(cache, bool, "cache")
    validators.validate_type(verbose, bool, "verbose")
    if not cache and cache_dir is not None:
        raise ValueError("cache_dir cannot be set when cache=False")
    if cache_dir is not None and (
        not isinstance(cache_dir, str) and not hasattr(cache_dir, "__fspath__")
    ):
        raise TypeError("cache_dir must be a path-like string, Path, or None")
    cache_root = files.path(
        _COMPAT_DATA_CACHE if cache_dir is None else cache_dir
    ).resolve()
    if cache:
        candidates = []
        if (
            _COMPAT_LAST_DIR is not None
            and files.parent(_COMPAT_LAST_DIR) == cache_root
        ):
            candidates.append(_COMPAT_LAST_DIR)
        if files.is_dir(cache_root):
            subdirs = [
                p
                for p in cache_root.iterdir()
                if p.is_dir() and _is_uuid4_name(p.name) and p != _COMPAT_LAST_DIR
            ]
            subdirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            candidates.extend(subdirs)
        for cached_dir in candidates:
            images_dir = cached_dir / "images_16"
            video_file = cached_dir / "video_32f.mp4"
            if _compatibility_cache_valid(images_dir, video_file):
                _COMPAT_LAST_DIR = cached_dir
                if emit is not None:
                    emit(f"DL ({time.monotonic() - started:.2f}s) {dataset} - cache hit and verified")
                return images_dir, video_file
    if emit is not None:
        emit(f"DL {dataset} - downloading benchmark inputs")
    target_dir = cache_root / str(uuid.uuid4())
    images_dir = target_dir / "images_16"
    video_file = target_dir / "video_32f.mp4"
    files.mkdir(cache_root)
    with tempfile.TemporaryDirectory(prefix="klygo-compat-", dir=cache_root) as tmp:
        download_dir = files.path(tmp) / "download"
        files.download(
            _COMPAT_DATA_URL,
            download_dir,
            backend="http",
            verbose=verbose if emit is None else False,
            retries=2,
        )
        downloaded = files.find(download_dir)
        if len(downloaded) != 1:
            raise FileNotFoundError(
                f"Expected one archive from {_COMPAT_DATA_URL}, found {len(downloaded)}"
            )
        extract_dir = files.path(tmp) / "extracted"
        archive.extract(downloaded[0], extract_dir, verbose=False)
        staged = extract_dir / "klygo-compatibility-inputs"
        if not files.is_dir(staged / "images_16"):
            staged = extract_dir
        files.move(staged, target_dir, overwrite=False)
    if not _compatibility_cache_valid(images_dir, video_file):
        files.remove(target_dir, missing_ok=True)
        raise FileNotFoundError(
            f"Default compatibility inputs missing or corrupted under {target_dir}"
        )
    _COMPAT_LAST_DIR = target_dir
    if emit is not None:
        emit(f"DL ({time.monotonic() - started:.2f}s) {dataset} - downloaded and verified")
    return images_dir, video_file


def _resolve_compatibility_inputs(
    source, video_source, *, cache=True, cache_dir=None, verbose=True, emit=None
):
    validators.validate_type(cache, bool, "cache")
    if not cache and cache_dir is not None:
        raise ValueError("cache_dir cannot be set when cache=False")
    if source is not None and video_source is not None:
        if cache_dir is not None:
            raise ValueError(
                "cache_dir cannot be used when both source and video_source are provided"
            )
        return source, video_source
    default_images, default_video = _default_compatibility_inputs(
        cache=cache, cache_dir=cache_dir, verbose=verbose,
        **({"emit": emit} if emit is not None else {}),
    )
    if source is None:
        source = default_images
    if video_source is None:
        video_source = default_video
    return source, video_source


def _plain(value, *, content=False):
    """Build deterministic, JSON-safe configuration and content identities."""
    if value is None or isinstance(value, (bool, int, float, str)):
        if content and isinstance(value, str) and files.is_file(value):
            return {
                "path": str(files.path(value).resolve()),
                "sha256": files.hash(value),
            }
        if content and isinstance(value, str) and files.is_dir(value):
            root = files.path(value).resolve()
            return {
                "directory": str(root),
                "files": {
                    str(p.relative_to(root)): files.hash(p) for p in files.find(root)
                },
            }
        return value
    if isinstance(value, dict):
        return {
            str(k): (
                {"redacted_sha256": hashlib.sha256(str(v).encode()).hexdigest()}
                if str(k).lower() in {"token", "use_auth_token", "password", "api_key"}
                or str(k).lower().endswith(("_token", "_password", "_api_key"))
                else _plain(v, content=content)
            )
            for k, v in sorted(value.items(), key=lambda x: str(x[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_plain(v, content=content) for v in value]
    if isinstance(value, Image.Image):
        return {
            "size": list(value.size),
            "mode": value.mode,
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    if isinstance(value, np.ndarray):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    if isinstance(value, media.LazyImage):
        return _plain(media.to_pil(value), content=content)
    if isinstance(value, media.MediaFrames):
        return [_plain(frame, content=content) for frame in value]
    if hasattr(value, "__fspath__"):
        return _plain(str(value), content=content)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return str(value)


def _digest(value):
    return hashlib.sha256(repr(_plain(value)).encode("utf-8")).hexdigest()


def _summarize_details(value):
    """Strip bulky raw frame payloads before persisting benchmark checkpoints."""
    plain = _plain(value)
    if isinstance(plain, dict) and "payload" in plain:
        payload = plain.pop("payload")
        plain["payload_sha256"] = hashlib.sha256(
            repr(payload).encode("utf-8")
        ).hexdigest()
    return plain


def _weights(model):
    """Fingerprint loaded values so resume cannot reuse a different checkpoint."""
    backend = getattr(model, "model", None)
    digest = hashlib.sha256()
    state = getattr(backend, "state_dict", None)
    if callable(state):
        partial = False
        for name, tensor in sorted(state().items()):
            digest.update(name.encode("utf-8"))
            if getattr(tensor, "is_meta", False):
                partial = True
                digest.update(b"offloaded-meta-parameter")
                continue
            torch = sys.modules.get("torch")
            if torch is not None and isinstance(tensor, getattr(torch, "Tensor", ())):
                tensor = tensor.detach().cpu()
                # Byte views also support bfloat16, which NumPy cannot represent.
                data = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
            else:
                data = np.asarray(
                    tensor.numpy() if hasattr(tensor, "numpy") else tensor
                )
            digest.update(str((list(tensor.shape), str(tensor.dtype))).encode("utf-8"))
            digest.update(data.tobytes())
        if partial:
            digest.update(
                repr(_plain(model._metadata.to_dict(), content=True)).encode()
            )
        return {
            "kind": "partial_state_dict" if partial else "state_dict",
            "sha256": digest.hexdigest(),
        }
    variables = getattr(backend, "weights", None)
    if variables is not None:
        for variable in variables:
            value = np.asarray(variable.numpy())
            digest.update(str((list(value.shape), str(value.dtype))).encode("utf-8"))
            digest.update(value.tobytes())
        return {"kind": "variables", "sha256": digest.hexdigest()}
    return {
        "kind": "metadata_only",
        "sha256": _digest(_plain(model._metadata.to_dict(), content=True)),
    }


def _environment(*, probe_torch=True):
    import klygo

    versions = {}
    for name in (
        "klygo",
        "numpy",
        "pillow",
        "torch",
        "transformers",
        "ultralytics",
        "torchvision",
        "keras",
        "keras-hub",
        "keras-cv",
        "tensorflow",
        "paddlepaddle",
        "mmdet",
        "detectron2",
        "opencv-python",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    root = files.path(__file__).parent.parent
    code = {
        str(p.relative_to(root)): files.hash(p)
        for p in files.find(root)
        if files.extension(p) in {".py", ".json"}
    }
    torch = sys.modules.get("torch") if probe_torch else None
    if probe_torch and torch is None:
        try:
            import torch
        except ImportError:
            torch = None
    gpu = (
        [
            {
                "name": torch.cuda.get_device_name(index),
                "memory_bytes": torch.cuda.get_device_properties(index).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ]
        if torch is not None and torch.cuda.is_available()
        else []
    )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "gpu": gpu,
        "source_version": getattr(klygo, "__version__", versions.get("klygo")),
        "versions": versions,
        "source_code_sha256": _digest(code),
    }


def _seeds(seed):
    """Validate and deduplicate explicit seeds while preserving their order."""
    values = list(seed) if isinstance(seed, (list, tuple)) else [seed]
    if not values:
        raise ValueError("seed must not be an empty list")
    for value in values:
        validators.validate_type(value, int, "seed")
        if isinstance(value, bool) or not 0 <= value < 2**32:
            raise ValueError("seed must be an integer between 0 and 2**32-1")
    return list(dict.fromkeys(values))


_ISOLATED_WORKER = ContextVar("klygo_isolated_benchmark_worker", default=False)


def _seed_metadata():
    applied = _ISOLATED_WORKER.get()
    return {
        "seed_applied": applied,
        "seed_scope": "isolated_worker" if applied else "caller_rng",
    }


@contextmanager
def _seeded(seed):
    # Borrowed instances must not reset another thread's process-global RNG.
    if not _ISOLATED_WORKER.get():
        yield
        return
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch = sys.modules.get("torch")
    if torch is None:
        try:
            import torch
        except ImportError:
            torch = None
    torch_state = torch.random.get_rng_state() if torch is not None else None
    cuda_states = (
        torch.cuda.get_rng_state_all()
        if torch is not None and torch.cuda.is_available()
        else None
    )
    try:
        random.seed(seed)
        np.random.seed(seed)
        if torch is not None:
            torch.manual_seed(seed)
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if torch is not None:
            torch.random.set_rng_state(torch_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)


class _Store:
    def __init__(
        self,
        root,
        manifest,
        resume,
        verbose,
        max_log_lines=25,
        log_interval=1,
        save_logs=True,
        log_timezone=None,
        log_color=False,
        timeout=600,
        *,
        progress=None,
    ):
        self.root, self.verbose = files.path(root), verbose
        files.mkdir(self.root)
        self.path = self.root / "checkpoint.json"
        self.report = {"schema_version": 1, "manifest": manifest, "cases": []}
        if files.exists(self.path):
            if not resume:
                raise FileExistsError("Benchmark checkpoint exists; use resume=True")
            previous = files.load(self.path, verbose=False)
            if previous["manifest"] != manifest:
                raise ValueError(
                    "Benchmark checkpoint manifest does not match this run"
                )
            self.report = previous
            files.remove(self.root / "completion.log", missing_ok=True)
        log_path = (self.root / "benchmark.log") if save_logs else None
        self.progress = progress if progress is not None else _Progress(
            verbose,
            max_log_lines,
            log_interval,
            log_path=log_path,
            log_timezone=log_timezone,
            log_color=log_color,
            timeout=timeout,
        )

    def case(self, name, action, *, expected=None, skip=None):
        previous = next((r for r in self.report["cases"] if r["id"] == name), None)
        if previous and previous["status"] in _REUSE:
            return
        record = {
            "id": name,
            "status": "RUNNING",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        self.report.update(complete=False, passed=False)
        self.report["cases"] = [r for r in self.report["cases"] if r["id"] != name] + [
            record
        ]
        self.flush()
        started = time.perf_counter()
        self.progress.update(f"RUNNING {name}")
        try:
            if skip:
                is_disabled = str(skip).startswith("Disabled by ")
                record.update(
                    status=(
                        "SKIP"
                        if is_disabled or name.startswith("modes/native_stream")
                        else "UNSUPPORTED"
                    ),
                    reason=skip,
                    **({"disabled": True} if is_disabled else {}),
                )
            else:
                with _capture(self.progress):
                    record["details"] = _summarize_details(action())
                record["status"] = "FAIL" if expected else "PASS"
                if expected:
                    record["reason"] = f"Expected {expected[0].__name__}: {expected[1]}"
        except Exception as error:
            status = "FAIL"
            if (
                expected
                and isinstance(error, expected[0])
                and expected[1] in str(error)
            ):
                status = "EXPECTED_ERROR"
            elif name == "device_map/auto" and isinstance(error, ImportError):
                status = "SKIPPED_ENVIRONMENT"
            elif (
                name == "device_map/auto"
                and isinstance(error, ValueError)
                and (
                    "does not support" in str(error)
                    and "device_map" in str(error)
                    or "_no_split_modules" in str(error)
                )
            ):
                status = "UNSUPPORTED"
            elif (
                isinstance(error, MemoryError)
                or type(error).__name__ == "OutOfMemoryError"
            ):
                status = "OOM"
            record.update(
                status=status, error_type=type(error).__name__, reason=str(error)
            )
            if status == "OOM":
                raise
        except BaseException:
            record["status"] = "INTERRUPTED"
            raise
        finally:
            record["seconds"] = time.perf_counter() - started
            self.flush()
            self.progress.update(
                f"{record['status']} {name} ({record['seconds']:.2f}s) {record.get('reason', '')}"
            )

    def flush(self):
        self.report["counts"] = dict(Counter(r["status"] for r in self.report["cases"]))
        files.save(self.path, self.report, overwrite=True, verbose=False)

    def close(self):
        if self.report.get("complete"):
            self.progress.update(f"COMPLETED {self.report.get('counts', {})}")
        self.progress.close()
        if self.report.get("complete"):
            files.save(
                self.root / "completion.log",
                datetime.now(timezone.utc).isoformat() + " COMPLETED\n",
                overwrite=True,
                verbose=False,
            )


def _images(source):
    if source is None:
        raise ValueError("Compatibility requires supplied real images (at least 2)")
    if hasattr(source, "__next__") or getattr(source, "is_stream", False):
        raise ValueError("Compatibility requires a finite, non-stream image source")
    images, _ = utils.resolve_images(source)
    try:
        result = [media.to_pil(image).convert("RGB") for image in images]
    finally:
        close = getattr(images, "close", None)
        if callable(close):
            close()
    if len(result) < 2:
        raise ValueError("Compatibility requires at least 2 images")
    return result


def _video(source, *, return_count=False):
    import cv2

    if source is None:
        raise ValueError(
            "Compatibility requires a supplied real video (at least 5 frames)"
        )
    capture = cv2.VideoCapture(str(source))
    count = 0
    try:
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            count += 1
    finally:
        capture.release()
    if count < 5:
        raise ValueError("Compatibility video must decode to at least 5 frames")
    path = files.path(source)
    return (path, count) if return_count else path


def _consume(
    model, source, expected_count=None, *, _output_path=None, _video_fps=None, **options
):
    result = None
    try:
        result = model.predict(source, verbose=False, **options)
        if options.get("native") or options.get("raw"):
            from ._benchmark_adapters import complete_native

            if isinstance(result, Iterator):
                consumed = 0
                for payload in result:
                    complete_native(payload)
                    consumed += 1
                return {
                    "native_type": f"{type(result).__module__}.{type(result).__name__}",
                    "batches": consumed,
                }
            complete_native(result)
            return {"native_type": f"{type(result).__module__}.{type(result).__name__}"}
        if not isinstance(result, Detections):
            raise AssertionError("Managed prediction must return Detections")
        if bool(result.is_packed) != bool(options.get("packed", False)):
            raise AssertionError("Packed output flag does not match the requested mode")
        frames = []
        from ._benchmark_logging import _sink

        sink = _sink.get()
        track_frames = bool(sink is not None and expected_count and expected_count >= 2)
        frame_step = max(1, (expected_count or 1) // 4) if track_frames else 1

        def checked_frames():
            for frame in result:
                boxes = np.asarray(frame.boxes, dtype=float).reshape(-1, 4)
                if not np.isfinite(boxes).all():
                    raise AssertionError("Output coordinates must be finite")
                if len(boxes) and not ((boxes[:, 2:] - boxes[:, :2]) > 0).all():
                    raise AssertionError("Output boxes must have positive area")
                if len(frame.uids) != len(set(frame.uids)):
                    raise AssertionError("Object UIDs must be unique within a frame")
                names = frame.names
                for cid, label in zip(frame.class_ids, frame.labels):
                    if names.get(cid) != label:
                        raise AssertionError(
                            "Output class IDs do not resolve against frame names"
                        )
                frames.append(
                    {
                        "names": names,
                        "frame_index": frame.frame_index,
                        "boxes": boxes.tolist(),
                        "labels": list(frame.labels),
                        "scores": list(frame.scores),
                        "class_ids": list(frame.class_ids),
                        "identity": list(frame.identity),
                        "image_size": list(frame.image_size),
                    }
                )
                if track_frames and (
                    len(frames) % frame_step == 0 or len(frames) == expected_count
                ):
                    sink(f"PROGRESS {len(frames)}/{expected_count} frames")
                yield frame

        if _output_path is None:
            for _ in checked_frames():
                pass
        else:
            # The public renderer consumes validation and inference in one pass.
            rendered = Detections(checked_frames(), stream=True)
            try:
                if _video_fps is None:
                    rendered.save_images(_output_path, extension=".png", overwrite=True)
                else:
                    rendered.save_video(_output_path, fps=_video_fps, overwrite=True)
            finally:
                rendered.close()
        if expected_count is not None and len(frames) != expected_count:
            raise AssertionError(
                f"Expected {expected_count} frames, received {len(frames)}"
            )
        indices = [f["frame_index"] for f in frames]
        if indices != sorted(indices) or len(indices) != len(set(indices)):
            raise AssertionError("Frame order or uniqueness changed")
        return {
            "frames": len(frames),
            "frame_indices": indices,
            "objects": sum(len(f["boxes"]) for f in frames),
            "payload": frames,
        }
    finally:
        close = getattr(result, "close", None)
        if callable(close):
            close()


def _cases(
    model,
    images,
    video,
    root,
    options,
    seed=42,
    *,
    source=None,
    input_root=None,
    modules=None,
    save_outputs=False,
    video_count=32,
    raw=True,
    native=True,
    stream=True,
    packed=True,
):
    """Yield independently selectable contracts; measurement stays in this engine."""

    def predict(source, count=None, **controls):
        return _consume(model, source, count, **{**options, **controls})

    def disabled_reason(flag_name):
        return f"Disabled by {flag_name}=False"

    yield "loading/info", lambda: model.info(), None, None
    axes = (raw, native, stream, packed)
    for r, n, s, p in itertools.product(
        *[(False, True) if enabled else (False,) for enabled in axes]
    ):
        expected = None
        if r and n:
            expected = (ValueError, "raw=True and native=True are mutually exclusive")
        elif p and (r or n):
            expected = (
                ValueError,
                "packed=True requires a materialized managed result",
            )
        elif r and s:
            expected = (ValueError, "stream=True is unavailable in raw mode")
        elif s and p:
            expected = (
                ValueError,
                "packed=True requires a materialized managed result",
            )
        controls = dict(raw=r, native=n, stream=s, packed=p)
        sample = images[:1]
        yield (
            f"modes/r{int(r)}n{int(n)}s{int(s)}p{int(p)}",
            lambda c=controls, s_img=sample: predict(s_img, len(s_img), **c),
            expected,
            None,
        )

    supports_model_stream = "stream" in model.metadata.get("model", {})
    raw_ms_off_skip = (
        disabled_reason("raw")
        if not raw
        else (None if supports_model_stream else "Backend does not register model_stream")
    )
    yield (
        "modes/raw_model_stream_off",
        lambda: predict(images[:1], 1, raw=True, model_stream=False),
        None,
        raw_ms_off_skip,
    )
    raw_ms_on_skip = (
        disabled_reason("raw")
        if not raw
        else (
            disabled_reason("stream")
            if not stream
            else (
                None
                if supports_model_stream
                else "Backend does not register model_stream"
            )
        )
    )
    yield (
        "modes/raw_model_stream_on",
        lambda: predict(images[:1], 1, raw=True, model_stream=True),
        None,
        raw_ms_on_skip,
    )

    locked_model_group = model.metadata.get("flags", {}).get("model") is False
    if supports_model_stream:
        non_raw_ms_skip = (
            disabled_reason("native")
            if not native
            else (
                None
                if locked_model_group
                else "Model group is mutable at prediction time"
            )
        )
        yield (
            "modes/native_model_stream_rejected",
            lambda: predict(images[:1], 1, native=True, model_stream=True),
            (ValueError, "locked at predict time")
            if non_raw_ms_skip is None
            else None,
            non_raw_ms_skip,
        )

    def raw_execution_locks():
        for label, bad_controls in (
            ("batch", {"batch": 2}),
            ("workers", {"workers": 2}),
            ("prefetch", {"prefetch": 2}),
            ("vid_stride", {"vid_stride": 2}),
            ("max_frames", {"max_frames": 5}),
        ):
            try:
                model.predict(images[:2], raw=True, verbose=False, **bad_controls)
            except ValueError as err:
                if "unavailable in raw mode" not in str(err):
                    raise
            else:
                raise AssertionError(
                    f"Raw mode unexpectedly accepted execution control {label}"
                )
        return {"raw_execution_locks": True}

    yield (
        "modes/raw_execution_locks",
        raw_execution_locks,
        None,
        None if raw else disabled_reason("raw"),
    )

    image_count = len(images)

    def image_outputs():
        target = root / "outputs" / "images" if save_outputs else None
        details = predict(images, image_count, _output_path=target)
        if save_outputs:
            details["artifact"] = "outputs/images"
        return details

    def video_outputs():
        target = root / "outputs" / "video.mp4" if save_outputs else None
        fps = None
        if save_outputs:
            info = media.load(video, indexed=True)
            try:
                fps = info.fps
            finally:
                info.close()
        details = predict(
            video, video_count, stream=True, _output_path=target, _video_fps=fps
        )
        if save_outputs:
            details["artifact"] = "outputs/video.mp4"
        return details

    yield "outputs/images_16", image_outputs, None, None
    yield (
        "outputs/video_32",
        video_outputs,
        None,
        None if stream else disabled_reason("stream"),
    )

    first = None
    if modules is None or "sources" in modules or "preprocessing" in modules:
        # File-source contracts reuse an existing directory or a disposable staging
        # area. Benchmark reports never retain copies of input media.
        if (isinstance(source, str) or hasattr(source, "__fspath__")) and files.is_dir(
            source
        ):
            folder = files.path(source)
            indexed = media.load(folder, indexed=True)
            try:
                first = indexed[0].path
            finally:
                indexed.close()
        else:
            folder = files.path(input_root) / "images"
            files.mkdir(folder)
            for index, image in enumerate(images):
                image.save(folder / f"{index:04}.png")
            first = folder / "0000.png"
    if modules is None or "sources" in modules:
        yield "sources/pil", lambda: predict(images[0], 1), None, None
        yield "sources/numpy", lambda: predict(np.asarray(images[0]), 1), None, None
        yield "sources/path", lambda: predict(first, 1), None, None
        yield "sources/directory", lambda: predict(folder, image_count), None, None

        def loaded_source(stream=False, indexed=False):
            from ._benchmark_logging import _sink

            sink = _sink.get()
            if sink is not None:
                kind = "lazy_stream" if stream else "indexed"
                sink(f"sources/{kind}: loading media")
            collection = media.load(folder, stream=stream, indexed=indexed)
            try:
                return predict(collection, image_count)
            finally:
                collection.close()

        yield "sources/indexed", lambda: loaded_source(indexed=True), None, None
        yield (
            "sources/lazy_stream",
            lambda: loaded_source(stream=True),
            None,
            None if stream else disabled_reason("stream"),
        )
    yield "batching/batch_2", lambda: predict(images[:2], 2, batch=2), None, None
    if len(images) >= 3:
        yield (
            "batching/incomplete_final_batch",
            lambda: predict(images[:3], 3, batch=2),
            None,
            None,
        )
    yield "scheduling/workers_2", lambda: predict(images[:2], 2, workers=2), None, None
    yield "scheduling/prefetch_2", lambda: predict(
        images[:2], 2, prefetch=2
    ), None, None
    yield "sampling/stride_2", lambda: predict(
        video, (video_count + 1) // 2, stream=stream, vid_stride=2
    ), None, None
    yield "sampling/max_frames_5", lambda: predict(
        video, min(5, video_count), stream=stream, max_frames=5
    ), None, None
    yield "prompts/baseline", lambda: predict(images[:1], 1), None, None

    def prompt_reuse():
        prompt = options.get("prompt", model.predict_config.get("prompt"))
        if prompt is None:
            names = model.names
            hook = getattr(model, "prompt_hook", None)
            prompt = (
                getattr(hook, "default_task", "<OD>")
                if not getattr(hook, "class_labels", True)
                else [next(iter(names.values()))] if names else ["object"]
            )
        predict(images[:1], 1, prompt=prompt)
        remembered = _plain(model.predict_config)
        cleared_options = {k: v for k, v in options.items() if k != "prompt"}
        _consume(model, images[:1], 1, **cleared_options)
        if _plain(model.predict_config) != remembered:
            raise AssertionError(
                "Omitting the prompt did not preserve remembered settings"
            )
        return {"remembered_prompt": model.predict_config.get("prompt")}

    yield "prompts/reuse", prompt_reuse, None, None
    required_prompt = (
        "GroundingDino" in model.class_name or "LocateAnything" in model.class_name
    )
    expected = (ValueError, "requires a non-empty") if required_prompt else None
    yield "prompts/clear", lambda: predict(images[:1], 1, prompt=None), expected, None

    def vocabulary_transitions():
        hook = getattr(model, "prompt_hook", None)
        if not getattr(hook, "class_labels", True):
            custom, different = "<OD>", "<DENSE_REGION_CAPTION>"
        elif model.names:
            labels = list(model.names.values())
            custom, different = labels[:2], labels[-1:]
        else:
            custom, different = ["dog", "cat"], ["person"]
        fixed = dict(model.names)
        saved_result = None
        saved_names = None
        calls, rows = [], []
        native = getattr(model, "model", None)
        callback = getattr(native, "set_classes", None)
        own = getattr(native, "__dict__", {}).get("set_classes")

        def counted(classes):
            calls.append(list(classes))
            return callback(classes)

        if callback is not None:
            native.set_classes = counted
        try:
            for label, override in (
                ("default", {"prompt": None}),
                ("custom", {"prompt": custom}),
                ("omitted", {}),
                ("same", {"prompt": custom}),
                ("different", {"prompt": different}),
                ("reset", {"prompt": None}),
            ):
                # Required-prompt wrappers explicitly reject reset; validate that contract.
                required = (
                    "GroundingDino" in model.class_name
                    or "LocateAnything" in model.class_name
                )
                if required and override.get("prompt", object()) is None:
                    try:
                        model.predict(images[:1], prompt=None, verbose=False)
                    except ValueError as error:
                        if "requires a non-empty" not in str(error):
                            raise
                        rows.append({"step": label, "status": "EXPECTED_ERROR"})
                        continue
                    raise AssertionError("Required prompt reset unexpectedly succeeded")
                before = len(calls)
                result = model.predict(images[:1], verbose=False, **override)
                try:
                    if model.names != fixed:
                        raise AssertionError("Prediction mutated fixed model.names")
                    if saved_result is not None and saved_result.names != saved_names:
                        raise AssertionError(
                            "A later prediction mutated previous result names"
                        )
                    if saved_result is None:
                        saved_result, saved_names = result, dict(result.names)
                    rows.append(
                        {
                            "step": label,
                            "status": "PASS",
                            "names": dict(result.names),
                            "set_classes_calls": len(calls) - before,
                        }
                    )
                finally:
                    result.close()
        finally:
            if callback is not None:
                if own is None:
                    delattr(native, "set_classes")
                else:
                    native.set_classes = own
        return {"transitions": rows, "set_classes_calls": len(calls)}

    yield "prompts/vocabulary_transitions", vocabulary_transitions, None, None
    yield "outputs/empty_input", lambda: predict([], 0), None, None

    def parity():
        from ._benchmark_logging import _sink

        sink = _sink.get()
        if sink is not None:
            sink("outputs/packed_parity: running packed=False")
        plain = predict(images[:1], 1)["payload"]
        if sink is not None:
            sink("outputs/packed_parity: running packed=True")
        packed = predict(images[:1], 1, packed=True)["payload"]
        for first, second in zip(plain, packed):
            if (
                first["labels"] != second["labels"]
                or first["class_ids"] != second["class_ids"]
            ):
                raise AssertionError("Packed labels differ from materialized output")
            np.testing.assert_allclose(
                first["boxes"], second["boxes"], atol=0.01, rtol=0
            )
            np.testing.assert_allclose(
                first["scores"], second["scores"], atol=0.0001, rtol=0
            )
        return {"parity": True}

    yield (
        "outputs/packed_parity",
        parity,
        None,
        None if packed else disabled_reason("packed"),
    )

    def traced():
        from ._benchmark_logging import _sink

        sink = _sink.get()
        source = media.load(first).transform(preprocessing.resize((64, 64)))
        try:
            if sink is not None:
                sink("preprocessing/resize_trace: running traced predict")
            result = predict(source, 1)
            if result["payload"][0]["image_size"] != list(images[0].size):
                raise AssertionError(
                    "Traced output did not restore the original image size"
                )
            resized = images[0].resize((64, 64), Image.Resampling.BILINEAR)
            if sink is not None:
                sink("preprocessing/resize_trace: running reference predict")
            reference = predict(resized, 1)["payload"][0]
            restored = result["payload"][0]
            if reference["labels"] != restored["labels"]:
                raise AssertionError("Trace restoration changed result labels")
            scale = np.array([images[0].width / 64, images[0].height / 64] * 2)
            expected = (
                np.asarray(reference["boxes"], dtype=float).reshape(-1, 4) * scale
            )
            np.testing.assert_allclose(
                np.asarray(restored["boxes"]).reshape(-1, 4),
                expected,
                atol=0.01,
                rtol=0,
            )
            return result
        finally:
            source.close()

    yield "preprocessing/resize_trace", traced, None, None

    def state():
        before = _plain(model.predict_config)
        model.benchmark(
            images[:1], iterations=1, warmup=0, seed=seed, verbose=False, **options
        )
        if _plain(model.predict_config) != before:
            raise AssertionError("Latency benchmark changed prediction configuration")
        return {"state_preserved": True}

    yield "state/latency_isolation", state, None, None

    def locked_group():
        before = _plain(model.predict_config)
        try:
            model.predict(
                images[:1], model_benchmark_invalid=True, verbose=False, **options
            )
        except ValueError:
            if _plain(model.predict_config) != before:
                raise AssertionError("Rejected parameters changed prediction state")
            return {"locked_group_rejected": True}
        raise AssertionError("Prediction accepted an override for a locked model group")

    locked = model.metadata.get("flags", {}).get("model") is False
    yield "state/locked_group", locked_group, None, (
        None if locked else "No locked model group"
    )

    def early_close():
        result = model.predict(images[:2], stream=True, verbose=False, **options)
        try:
            next(iter(result))
        finally:
            result.close()
        if native:
            nat_stream = model.predict(
                images[:2], native=True, stream=True, verbose=False, **options
            )
            try:
                next(iter(nat_stream))
            finally:
                nat_stream.close()
        return predict(images[:1], 1)

    yield (
        "cleanup/early_stream_close",
        early_close,
        None,
        None if stream else disabled_reason("stream"),
    )

    eligible = getattr(model, "_supports_device_map", False)

    def device_map():
        from klygo import models
        from ._benchmark_logging import _sink

        sink = _sink.get()
        reuse_loaded = model.metadata.get("model", {}).get("device_map") == "auto"
        mapped = None
        try:
            if reuse_loaded:
                if sink is not None:
                    sink("device_map/auto: reusing loaded device_map='auto' model")
                mapped = model
            else:
                metadata = model._metadata.to_dict()
                metadata["model"]["device_map"] = "auto"
                metadata["model"]["device"] = None
                if sink is not None:
                    sink("device_map/auto: loading model")
                mapped = models.load(metadata)
            placement = getattr(mapped.model, "hf_device_map", None)
            params = getattr(mapped.model, "parameters", None)
            actual_devices = (
                sorted({str(p.device) for p in params()}) if callable(params) else []
            )
            if "meta" in actual_devices:
                raise AssertionError(
                    "Model retained unmaterialized 'meta' parameters after device_map"
                )
            if not placement and not actual_devices:
                raise AssertionError(
                    "Loader did not expose hf_device_map or placed model parameters"
                )
            if sink is not None:
                sink("device_map/auto: loaded, predicting")
            outcome = _consume(mapped, images[:1], 1, **options)
            outcome["hf_device_map"] = placement
            outcome["actual_devices"] = actual_devices
            return outcome
        finally:
            if mapped is not None and mapped is not model:
                del mapped
                gc.collect()

    yield (
        "device_map/auto",
        device_map,
        None,
        (
            None
            if eligible
            else "This wrapper does not declare Hugging Face device mapping"
        ),
    )


def _validate_compatibility(
    iterations,
    warmup,
    seed,
    modules,
    options,
    *,
    raw=True,
    native=True,
    stream=True,
    packed=True,
):
    for name, value in (
        ("raw", raw),
        ("native", native),
        ("stream", stream),
        ("packed", packed),
    ):
        validators.validate_type(value, bool, name)
    for name, value in (("iterations", iterations), ("warmup", warmup)):
        if value is not None:
            validators.validate_count(value, name, minimum=0 if name == "warmup" else 1)
    if iterations not in (None, 1) or warmup not in (None, 0):
        raise ValueError("Compatibility requires iterations=1 and warmup=0")
    validators.validate_type(seed, int, "seed")
    if isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32-1")
    if modules is not None:
        validators.validate_type(modules, Sequence, "modules")
        if isinstance(modules, str):
            raise TypeError("modules must be a sequence of module names, not a string")
    selected = list(MODULES if modules is None else modules)
    if (
        not selected
        or len(set(selected)) != len(selected)
        or set(selected) - set(MODULES)
    ):
        raise ValueError(f"modules must be unique names from {MODULES}")
    forbidden = set(options) & {
        "raw",
        "native",
        "stream",
        "packed",
        "batch",
        "workers",
        "prefetch",
        "vid_stride",
        "max_frames",
    }
    if forbidden:
        raise ValueError(f"Compatibility owns execution controls: {sorted(forbidden)}")
    return selected


def _validate_output_saving(save_outputs, preset, modules, save):
    validators.validate_type(save_outputs, bool, "save_outputs")
    if save_outputs:
        if preset not in {"compatibility", "representative"}:
            raise ValueError(
                "save_outputs requires a compatibility or representative preset"
            )
        if (
            preset == "compatibility"
            and modules is not None
            and "outputs" not in modules
        ):
            raise ValueError(
                "save_outputs requires compatibility with the outputs module"
            )
        if save is None:
            raise ValueError("save_outputs requires a save directory")


def compatibility(
    model,
    source,
    *,
    video_source,
    modules,
    seed,
    save,
    resume,
    verbose,
    preset,
    iterations,
    warmup,
    options,
    raw=True,
    native=True,
    stream=True,
    packed=True,
    max_log_lines=25,
    log_interval=1,
    save_outputs=False,
    save_logs=True,
    log_timezone=None,
    log_color=False,
    cache=True,
    cache_dir=None,
    timeout=600,
):
    _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
    _validate_output_saving(save_outputs, preset, modules, save)
    if preset != "compatibility":
        raise ValueError(
            "Supported suite preset: compatibility; Level 2/3 profiles are not implemented"
        )
    selected = _validate_compatibility(
        iterations,
        warmup,
        seed,
        modules,
        options,
        raw=raw,
        native=native,
        stream=stream,
        packed=packed,
    )
    for name, value in (
        ("resume", resume),
        ("verbose", verbose),
        ("save_logs", save_logs),
        ("cache", cache),
    ):
        validators.validate_type(value, bool, name)
    if resume and save is None:
        raise ValueError("resume requires a save directory")
    options = dict(options)
    if "prompt" not in options and model.predict_config.get("prompt") is None:
        if "GroundingDino" in model.class_name or (
            "YOLOWorld" in model.class_name
            and not model.metadata.get("model", {}).get("default_classes")
        ):
            options["prompt"] = ["person", "car"]
        elif "LocateAnything" in model.class_name:
            options["prompt"] = ["person"]
        elif "Florence2" in model.class_name:
            options["prompt"] = "<OD>"
    source, video_source = _resolve_compatibility_inputs(
        source, video_source, cache=cache, cache_dir=cache_dir, verbose=verbose
    )
    images = _images(source)
    with tempfile.TemporaryDirectory(prefix="klygo-benchmark-") as temporary:
        root = files.path(save if save is not None else temporary)
        # Validate before generating inputs or opening logs in an existing run.
        if files.exists(root / "checkpoint.json") and not resume:
            raise FileExistsError("Benchmark checkpoint exists; use resume=True")
        video, video_count = _video(video_source, return_count=True)
        manifest = {
            "inference_contract": "raw-forward-native-media-l1-v2",
            "compatibility_contract": "l1-rnsp-v2",
            "concurrency_contract": "instance-isolated-v1",
            "runtime_policy": "single-runtime-per-model-v1",
            "preset": preset,
            "save_outputs": save_outputs,
            "modules": selected,
            "compatibility_flags": {
                "raw": raw,
                "native": native,
                "stream": stream,
                "packed": packed,
            },
            "seed": seed,
            **_seed_metadata(),
            "model": _plain(model._metadata.to_dict(), content=True),
            "class": model.class_name,
            "predict_config": _plain(model.predict_config),
            "options": _plain(options),
            "load_options": _plain(
                {
                    key: model.metadata.get("model", {}).get(key)
                    for key in ("device", "dtype", "device_map")
                }
            ),
            "runtime_backend": utils._benchmark_runtime(getattr(model, "model", None))[
                0
            ],
            "weights": _weights(model),
            "images": _plain(images),
            "video_sha256": files.hash(video),
            "synthetic_images": False,
            "synthetic_video": False,
            "environment": _environment(),
        }
        store = _Store(
            root,
            manifest,
            resume,
            verbose,
            max_log_lines,
            log_interval,
            save_logs=bool(save_logs and save is not None),
            log_timezone=log_timezone,
            log_color=log_color,
            timeout=timeout,
        )
        try:
            with model._isolated_prediction_state():
                for name, action, expected, skip in _cases(
                    model,
                    images,
                    video,
                    root,
                    options,
                    seed=seed,
                    source=source,
                    input_root=temporary,
                    modules=selected,
                    save_outputs=save_outputs,
                    video_count=video_count,
                    raw=raw,
                    native=native,
                    stream=stream,
                    packed=packed,
                ):
                    if name.split("/")[0] in selected:
                        # Every module starts from the caller's original state.
                        with model._isolated_prediction_state(), _seeded(seed):
                            store.case(name, action, expected=expected, skip=skip)
            store.report["complete"] = True
            store.report["passed"] = not any(
                r["status"] not in _REUSE | {"UNSUPPORTED", "SKIP"}
                for r in store.report["cases"]
            )
            cases = store.report["cases"]
            counts = store.report.get("counts", {})
            disabled_count = sum(1 for r in cases if r.get("disabled"))
            unsupported_count = counts.get("UNSUPPORTED", 0)
            executed_count = sum(
                1 for r in cases if r.get("status") not in {"SKIP", "UNSUPPORTED"}
            )
            store.report["coverage"] = {
                "modules": selected,
                "enabled_axes": {
                    "raw": raw,
                    "native": native,
                    "stream": stream,
                    "packed": packed,
                },
                "planned": len(cases),
                "executed": executed_count,
                "disabled": disabled_count,
                "unsupported": unsupported_count,
                "passed": counts.get("PASS", 0),
                "expected_error": counts.get("EXPECTED_ERROR", 0),
                "failed": sum(
                    1
                    for r in cases
                    if r.get("status") not in _REUSE | {"UNSUPPORTED", "SKIP"}
                ),
                "full_l1_coverage": (
                    selected == list(MODULES) and raw and native and stream and packed
                ),
            }
            store.flush()
            files.save(
                root / "summary.json", store.report, overwrite=True, verbose=False
            )
            return store.report
        finally:
            store.close()
