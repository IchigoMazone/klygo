"""Common utilities and preprocessing helpers for AI models (`klygo.models.utils`)."""

import os
import sys
import time
import logging
import warnings
from pathlib import Path
from typing import Any, List, Dict, Union, Tuple, Optional, Mapping, Sequence
from copy import deepcopy
from functools import partial
import PIL.Image
from box import Box

from klygo import files

__all__ = ["suppress_warnings"]


def _synchronize_torch_benchmark() -> None:
    """Fence visible Torch accelerators, including sharded/offloaded models."""
    torch = sys.modules["torch"]
    if torch.cuda.is_initialized():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)
    if torch.backends.mps.is_available():
        torch.mps.synchronize()


def _benchmark_runtime(model: Any) -> tuple[str, Any]:
    """Select a native barrier from the actual model without importing frameworks."""
    keras = sys.modules.get("keras")
    tensorflow = sys.modules.get("tensorflow")
    torch = sys.modules.get("torch")
    paddle = sys.modules.get("paddle")
    pending, seen = [model], set()
    while pending:
        native = pending.pop()
        if native is None or id(native) in seen:
            continue
        seen.add(id(native))
        if keras is not None and isinstance(native, getattr(keras, "Model", ())):
            engine = keras.backend.backend()
            if engine == "torch":
                return "keras-torch", _synchronize_torch_benchmark
            if engine == "tensorflow":
                return "keras-tensorflow", tensorflow.test.experimental.sync_devices
            raise NotImplementedError(
                f"Benchmark synchronization is unavailable for Keras {engine}"
            )
        if torch is not None and isinstance(
            native, getattr(getattr(torch, "nn", None), "Module", ())
        ):
            return "torch", _synchronize_torch_benchmark
        if tensorflow is not None and (
            isinstance(native, getattr(tensorflow, "Module", ()))
            or type(native).__module__.startswith("tensorflow.")
        ):
            return "tensorflow", tensorflow.test.experimental.sync_devices
        if paddle is not None and isinstance(
            native, getattr(getattr(paddle, "nn", None), "Layer", ())
        ):
            parameter = next(iter(native.parameters()), None)
            if parameter is not None and not parameter.place.is_cpu_place():
                return "paddle", partial(paddle.device.synchronize, parameter.place)
            return "paddle", lambda: None
        # RF-DETR owns a native model behind its inference facade and model context.
        pending.extend(
            getattr(native, name, None)
            for name in ("model", "_native_model", "inference_model")
        )
    return "custom", lambda: None


def clone_value(value: Any) -> Any:
    """Return an independent structural copy without full ``deepcopy`` overhead."""
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, dict):
        return {key: clone_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_value(item) for item in value)
    if isinstance(value, set):
        return {clone_value(item) for item in value}
    copy_method = getattr(value, "copy", None)
    if callable(copy_method) and type(value).__module__.startswith("numpy"):
        return copy_method()
    return deepcopy(value)


class _SizedStream:
    """Lazy stream iterable preserving known strided/capped item count."""

    def __init__(self, factory: Any, count: int) -> None:
        self._factory = factory
        self._count = max(0, int(count))
        self._gen: Any = None

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> "_SizedStream":
        if self._gen is None:
            self._gen = self._factory()
        return self

    def __next__(self) -> Any:
        if self._gen is None:
            self._gen = self._factory()
        return next(self._gen)

    def close(self) -> None:
        if self._gen is not None:
            close = getattr(self._gen, "close", None)
            if callable(close):
                close()


import functools


def suppress_warnings(func=None) -> Any:
    """Suppress Python warnings as a context manager or decorator."""

    class SuppressContext:
        def __enter__(self):
            suppress_ai_warnings()
            self._ctx = warnings.catch_warnings()
            self._ctx.__enter__()
            warnings.filterwarnings("ignore")
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self._ctx.__exit__(exc_type, exc_val, exc_tb)

        def __call__(self, fn):
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                with self:
                    return fn(*args, **kwargs)

            return wrapper

    if func is not None:
        return SuppressContext()(func)
    return SuppressContext()


def suppress_ai_warnings() -> None:
    """
    Configure quiet AI-library logging without importing optional frameworks.

    Importing Torch or Transformers merely to change their logger would defeat
    Klygo's lazy optional-dependency contract. Python logging configuration is
    name-based, so these levels also apply if a framework is imported later.
    """
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN_WARNING"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    warnings.filterwarnings("ignore")

    for logger_name in [
        "accelerate",
        "huggingface_hub",
        "huggingface_hub.utils._http",
        "transformers",
        "urllib3",
        "torch",
    ]:
        logging.getLogger(logger_name).setLevel(logging.ERROR)


RESERVED_METADATA_KEYS = frozenset(
    {
        "backend",
        "class",
        "config",
        "details",
        "flags",
        "model_id",
        "implementation",
        "num_params",
        "option",
        "priority",
        "parameter_groups",
        "profile",
        "revision",
        "task",
    }
)


def normalize_flags(value: Mapping[str, bool] | Sequence[str]) -> Dict[str, bool]:
    """Validate parameter groups and their predict-time override permissions.

    Mappings preserve an explicit permission for every group.  A sequence is
    accepted for compatibility and grants predict-time overrides to every
    declared group.
    """
    if isinstance(value, (str, bytes)):
        raise TypeError("flags must be a mapping or a sequence of group names")

    items = (
        value.items()
        if isinstance(value, Mapping)
        else ((name, True) for name in value)
    )
    normalized: Dict[str, bool] = {}
    for raw_name, permission in items:
        name = str(raw_name).strip()
        if not name:
            raise ValueError("parameter group names must not be empty")
        if name in RESERVED_METADATA_KEYS:
            raise ValueError(
                f"Reserved metadata key {name!r} cannot be a parameter group"
            )
        if name in normalized:
            raise ValueError(f"Duplicate parameter group {name!r}")
        if not isinstance(permission, bool):
            raise TypeError(f"Flag permission for {name!r} must be a bool")
        normalized[name] = permission

    if not normalized:
        raise ValueError("At least one parameter group is required")
    return normalized


def normalize_implementation(value: Any) -> Optional[str]:
    """Return an import path for a model class declaration."""
    if value is None:
        return None
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise TypeError("implementation must be a class, non-empty import path, or None")


def normalize_metadata(value: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return canonical model metadata with parameter groups at the top level.

    The former ``config={...}`` wrapper is accepted for compatibility and
    flattened without overwriting explicitly supplied top-level groups.
    """
    result = clone_value(dict(value or {}))
    legacy_profile = result.pop("profile", None)
    if legacy_profile is not None:
        if not isinstance(legacy_profile, Mapping):
            raise TypeError("metadata['profile'] must be a mapping")
        result.setdefault("details", clone_value(dict(legacy_profile)))
    legacy_config = result.pop("config", None)
    if legacy_config is not None:
        if not isinstance(legacy_config, Mapping):
            raise TypeError("metadata['config'] must be a mapping")
        for group, parameters in legacy_config.items():
            result.setdefault(group, clone_value(parameters))
    legacy_groups = result.pop("parameter_groups", None)
    if legacy_groups is not None:
        result.setdefault("flags", legacy_groups)
    if "flags" in result:
        result["flags"] = normalize_flags(result["flags"])
    if "class" in result:
        result["class"] = normalize_implementation(result["class"])
    return result


def parameter_groups(metadata: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return parameter mappings in the order declared by ``flags``."""
    discovered: Dict[str, Dict[str, Any]] = {}
    for name, parameters in metadata.items():
        if name in RESERVED_METADATA_KEYS:
            continue
        if isinstance(parameters, Mapping):
            discovered[str(name)] = clone_value(dict(parameters))

    declaration = metadata.get("flags")
    if declaration is None:
        return discovered

    names = normalize_flags(declaration)
    undeclared = tuple(name for name in discovered if name not in names)
    if undeclared:
        raise ValueError(f"Metadata contains undeclared parameter groups: {undeclared}")
    return {name: discovered.get(name, {}) for name in names}


def runtime_groups(metadata: Mapping[str, Any]) -> Tuple[str, ...]:
    """Return groups whose parameters may be overridden by ``predict``."""
    declaration = metadata.get("flags")
    if declaration is None:
        return tuple(parameter_groups(metadata))
    permissions = normalize_flags(declaration)
    return tuple(name for name, allowed in permissions.items() if allowed)


def normalize_priority(
    groups: Mapping[str, Any],
    value: Optional[Mapping[str, Any]],
) -> Dict[str, List[str]]:
    """Validate the original parameter names accepted without group prefixes."""
    available = tuple(str(name) for name in groups)
    result: Dict[str, List[str]] = {}
    owners: Dict[str, str] = {}

    for raw_group, raw_names in dict(value or {}).items():
        group = str(raw_group)
        if group not in groups:
            raise ValueError(
                f"Priority group {group!r} is not present in metadata. "
                f"Available groups: {available}."
            )
        if isinstance(raw_names, str):
            names = (raw_names,)
        else:
            try:
                names = tuple(str(name) for name in raw_names)
            except TypeError as exc:
                raise TypeError(
                    f"Priority parameters for group {group!r} must be an iterable of names."
                ) from exc

        normalized = []
        for name in names:
            if not name or name.startswith("_") or name.endswith("_"):
                raise ValueError(f"Invalid priority parameter name {name!r}.")
            if name in {
                "stream",
                "native",
                "batch",
                "workers",
                "prefetch",
                "vid_stride",
                "max_frames",
                "packed",
                "verbose",
            }:
                raise ValueError(
                    f"Execution control {name!r} cannot be declared as a priority parameter. "
                    f"Model-specific parameters must use prefixed syntax such as '<group>_{name}'."
                )
            previous = owners.get(name)
            if previous is not None and previous != group:
                raise ValueError(
                    f"Priority parameter {name!r} belongs to multiple groups: "
                    f"{previous!r} and {group!r}."
                )
            owners[name] = group
            if name not in normalized:
                normalized.append(name)
        result[group] = normalized
    return result


def resolve_metadata(
    metadata: Mapping[str, Any],
    kwargs: Optional[Mapping[str, Any]] = None,
    *,
    runtime: bool = False,
) -> Box:
    """Merge call parameters into a copied metadata object.

    Priority parameters use their original names. Every other parameter must
    use ``<group>_<name>`` or be supplied as a mapping under the group name.
    Invalid and duplicate destinations raise ``ValueError`` instead of being
    discarded.
    """
    resolved = normalize_metadata(metadata)
    groups = parameter_groups(resolved)
    if not groups:
        if kwargs:
            raise ValueError("Model metadata does not define any parameter groups.")
        return Box(resolved)

    raw_priority = resolved.get("priority")
    priority = normalize_priority(groups, raw_priority)
    resolved["priority"] = priority if raw_priority is not None else None
    priority_owner = {
        parameter: group
        for group, parameters in priority.items()
        for parameter in parameters
    }
    destinations: Dict[Tuple[str, str], str] = {}
    group_names = sorted(groups, key=len, reverse=True)
    mutable_groups = set(runtime_groups(resolved)) if runtime else set(groups)

    def ensure_mutable(group: str) -> None:
        if group not in mutable_groups:
            raise ValueError(
                f"Parameter group {group!r} is locked at predict time. "
                f"Runtime-overridable groups: {tuple(runtime_groups(resolved))}."
            )

    for raw_name, value in dict(kwargs or {}).items():
        name = str(raw_name)
        if name in groups:
            ensure_mutable(name)
            if not isinstance(value, Mapping):
                raise TypeError(f"Parameter group {name!r} must be a mapping.")
            for parameter, parameter_value in value.items():
                destination = (name, str(parameter))
                previous = destinations.get(destination)
                if previous is not None:
                    raise ValueError(
                        f"Parameter {name}.{parameter} was provided more than once "
                        f"using {previous!r} and {name!r}."
                    )
                destinations[destination] = name
                groups[name][str(parameter)] = parameter_value
            continue

        owner = priority_owner.get(name)
        parameter = name
        source = name
        if owner is None:
            for group in group_names:
                prefix = f"{group}_"
                if name.startswith(prefix) and len(name) > len(prefix):
                    owner = group
                    parameter = name[len(prefix) :]
                    break

        if owner is None:
            available = tuple(groups)
            raise ValueError(
                f"Parameter {name!r} is neither a priority parameter nor prefixed "
                f"with an available group. Available groups: {available}."
            )

        ensure_mutable(owner)

        destination = (owner, parameter)
        previous = destinations.get(destination)
        if previous is not None:
            raise ValueError(
                f"Parameter {owner}.{parameter} was provided more than once "
                f"using {previous!r} and {source!r}."
            )
        destinations[destination] = source
        groups[owner][parameter] = value

    for group, parameters in groups.items():
        resolved[group] = parameters
    return Box(resolved)


def resolve_images(
    source: Any,
    step: int = 1,
    max_frames: Optional[int] = None,
    stream: bool = False,
    pixel_backend: str = "pil",
    copy_pil: bool = True,
) -> Tuple[Union[List[PIL.Image.Image], Any], bool]:
    """Resolve input media sources via :mod:`klygo.media`.

    Supports ``stream=True`` to return a lazy generator for large videos or
    image sequences without loading all frames into memory at once.
    """
    from klygo import media

    step = max(1, int(step))

    # Streaming / generator path
    if stream:
        raw_stream = None
        total_frames = None
        fps_val = 30.0
        if isinstance(source, (str, Path)):
            raw_stream = media.load(
                source,
                stream=True,
                backend=pixel_backend,
                sample_rate=step,
                max_frames=max_frames,
                verbose=False,
            )
            is_single = raw_stream.source_type == "image"
            return raw_stream, is_single
        elif hasattr(source, "shape") and getattr(source, "ndim", 0) in (2, 3):
            raw_stream = [source]
            total_frames = 1
        elif getattr(source, "is_stream", False) or (
            hasattr(source, "__iter__") and not isinstance(source, (list, tuple))
        ):
            raw_stream = source
            total_frames = None
            fps_val = getattr(source, "fps", 30.0)
        else:
            raw_stream = source if isinstance(source, (list, tuple)) else [source]
            total_frames = len(raw_stream)

        def _build_generator():
            count = 0
            for idx, item in enumerate(raw_stream):
                if max_frames is not None and count >= max_frames:
                    break
                if idx % step == 0:
                    count += 1
                    if isinstance(item, media.LazyImage):
                        yield item
                    else:
                        if isinstance(item, (str, Path)):
                            loaded = media.load(
                                item, backend=pixel_backend, verbose=False
                            )
                            item = (
                                loaded[0]
                                if isinstance(loaded, (list, media.MediaFrames))
                                else loaded
                            )
                            if isinstance(item, media.LazyImage):
                                yield item
                                continue
                        if (
                            isinstance(item, PIL.Image.Image)
                            and not copy_pil
                            and item.mode == "RGB"
                        ):
                            yield item
                            continue
                        pil_img = media.to_pil(item)
                        if pil_img.mode != "RGB":
                            pil_img = pil_img.convert("RGB")
                        if hasattr(item, "path"):
                            pil_img.path = item.path
                        elif isinstance(item, (str, Path)):
                            pil_img.path = files.path(item)
                        yield pil_img

        is_single = False
        if isinstance(source, (str, Path)):
            is_single = files.extension(str(source)).lower() not in media.VIDEO_SUFFIXES
        elif isinstance(source, PIL.Image.Image):
            is_single = True
        elif hasattr(source, "shape") and getattr(source, "ndim", 0) in (2, 3):
            is_single = True

        if total_frames is not None:
            expected = (int(total_frames) + step - 1) // step
            if max_frames is not None:
                expected = min(expected, int(max_frames))
            return _SizedStream(_build_generator, expected), is_single
        return _build_generator(), is_single

    # In-memory list path (standard RAM mode)
    if isinstance(source, (str, Path)):
        raw_list = media.load(
            source, backend=pixel_backend, indexed=True, verbose=False
        )
        is_single = raw_list.source_type == "image"
    elif isinstance(source, media.MediaFrames):
        raw_list = source
        is_single = source.source_type == "image"
    elif isinstance(source, media.LazyImage):
        return [source], True
    elif isinstance(source, PIL.Image.Image):
        return [
            source if (not copy_pil and source.mode == "RGB") else source.convert("RGB")
        ], True
    elif hasattr(source, "shape"):
        if getattr(source, "ndim", 0) in (2, 3):
            return [media.to_pil(source).convert("RGB")], True
        elif getattr(source, "ndim", 0) == 4:
            batch_list = [media.to_pil(img).convert("RGB") for img in source]
            if step > 1:
                batch_list = batch_list[::step]
            if max_frames is not None and max_frames > 0:
                batch_list = batch_list[:max_frames]
            return batch_list, False
        raw_list = list(source)
        is_single = False
    elif isinstance(source, (list, tuple)):
        raw_list = list(source)
        is_single = len(raw_list) == 1
    elif hasattr(source, "__iter__"):
        raw_list = list(source)
        is_single = len(raw_list) == 1
    else:
        raise TypeError(f"Invalid source input type '{type(source).__name__}'.")

    if not raw_list:
        return [], is_single

    if step > 1:
        raw_list = raw_list[::step]
    if max_frames is not None and max_frames > 0:
        raw_list = raw_list[:max_frames]

    if isinstance(raw_list, media.MediaFrames):
        return raw_list, is_single

    cleaned_images = []
    for item in raw_list:
        if isinstance(item, media.LazyImage):
            cleaned_images.append(item)
            continue
        if isinstance(item, (str, Path)):
            loaded = media.load(item, backend=pixel_backend, verbose=False)
            item = (
                loaded[0] if isinstance(loaded, (list, media.MediaFrames)) else loaded
            )
            if isinstance(item, media.LazyImage):
                cleaned_images.append(item)
                continue
        if isinstance(item, PIL.Image.Image) and not copy_pil and item.mode == "RGB":
            cleaned_images.append(item)
            continue
        pil_img = media.to_pil(item)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        if hasattr(item, "path"):
            pil_img.path = item.path
        elif isinstance(item, (str, Path)):
            pil_img.path = files.path(item)
        cleaned_images.append(pil_img)

    return cleaned_images, is_single


def normalize_prompt(text_prompt: Union[str, List[str]]) -> List[str]:
    """Normalize label prompts using the same policy as detection prompt hooks."""
    from klygo.models.detection.hooks import TextPrompt

    return TextPrompt().normalize(text_prompt)


def backend_family(backend: Optional[str]) -> str:
    """Normalize decorated backend names such as ``'Hugging Face (Offline)'`` to ``'Hugging Face'``."""
    return (backend or "").split(" (", 1)[0]


def _native_inputs(source: Any) -> tuple[list[Any], bool]:
    """Normalize in-memory native inputs without invoking Klygo media decoding."""
    from os import PathLike

    if isinstance(source, (str, bytes, PathLike)) or getattr(
        source, "is_stream", False
    ):
        raise TypeError(
            "This backend requires in-memory native inputs; use native=False for paths, videos, or MediaFrames"
        )
    if isinstance(source, (list, tuple)):
        if not source:
            raise ValueError("native input must contain at least one item")
        return list(source), False
    return [source], True
