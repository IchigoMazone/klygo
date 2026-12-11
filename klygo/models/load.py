"""AI model resolution and instantiation helpers (`klygo.models.load`).
"""

import os
import fnmatch
import importlib
import warnings
from typing import Dict, Any, Optional, Union, Mapping, Sequence
from functools import lru_cache
from box import Box

from klygo import files
from .base import BaseModel
from . import utils
from .detection.base import Detector

__all__ = ["load", "export", "configure", "get_backend"]

CLASS_MAPPING = {
    "DETRDetect": "klygo.models.detection.detectors.huggingface_detr.DETRDetect",
    "klygo.models.detection.DETRDetect": "klygo.models.detection.detectors.huggingface_detr.DETRDetect",
    "klygo.models.detection.detectors.huggingface_detr.DETRDetect": "klygo.models.detection.detectors.huggingface_detr.DETRDetect",
    "SuperGradientsYOLONASDetect": "klygo.models.detection.detectors.super_gradients_yolo_nas.SuperGradientsYOLONASDetect",
    "klygo.models.detection.SuperGradientsYOLONASDetect": "klygo.models.detection.detectors.super_gradients_yolo_nas.SuperGradientsYOLONASDetect",
    "RFDETRDetect": "klygo.models.detection.detectors.roboflow_rf_detr.RFDETRDetect",
    "klygo.models.detection.RFDETRDetect": "klygo.models.detection.detectors.roboflow_rf_detr.RFDETRDetect",
    "TorchTinyYOLOV2Detect": "klygo.models.detection.detectors.torch_tiny_yolov2.TorchTinyYOLOV2Detect",
    "klygo.models.detection.TorchTinyYOLOV2Detect": "klygo.models.detection.detectors.torch_tiny_yolov2.TorchTinyYOLOV2Detect",
    "klygo.models.detection.detectors.torch_tiny_yolov2.TorchTinyYOLOV2Detect": "klygo.models.detection.detectors.torch_tiny_yolov2.TorchTinyYOLOV2Detect",
    "KerasTinyYOLOV2Detect": "klygo.models.detection.detectors.keras_tiny_yolov2.KerasTinyYOLOV2Detect",
    "klygo.models.detection.KerasTinyYOLOV2Detect": "klygo.models.detection.detectors.keras_tiny_yolov2.KerasTinyYOLOV2Detect",
    "klygo.models.detection.detectors.keras_tiny_yolov2.KerasTinyYOLOV2Detect": "klygo.models.detection.detectors.keras_tiny_yolov2.KerasTinyYOLOV2Detect",
    "Florence2Detect": "klygo.models.detection.detectors.huggingface_florence2.Florence2Detect",
    "klygo.models.detection.Florence2Detect": "klygo.models.detection.detectors.huggingface_florence2.Florence2Detect",
    "klygo.models.detection.detectors.huggingface_florence2.Florence2Detect": "klygo.models.detection.detectors.huggingface_florence2.Florence2Detect",
    "KerasCVYOLOV8Detect": "klygo.models.detection.detectors.keras_cv_yolov8.KerasCVYOLOV8Detect",
    "klygo.models.detection.KerasCVYOLOV8Detect": "klygo.models.detection.detectors.keras_cv_yolov8.KerasCVYOLOV8Detect",
    "klygo.models.detection.detectors.keras_cv_yolov8.KerasCVYOLOV8Detect": "klygo.models.detection.detectors.keras_cv_yolov8.KerasCVYOLOV8Detect",
    "KerasHubRetinaNetDetect": "klygo.models.detection.detectors.keras_hub_retinanet.KerasHubRetinaNetDetect",
    "klygo.models.detection.KerasHubRetinaNetDetect": "klygo.models.detection.detectors.keras_hub_retinanet.KerasHubRetinaNetDetect",
    "klygo.models.detection.detectors.keras_hub_retinanet.KerasHubRetinaNetDetect": "klygo.models.detection.detectors.keras_hub_retinanet.KerasHubRetinaNetDetect",
    "PaddlePPYOLOEDetect": "klygo.models.detection.detectors.paddle_ppyoloe.PaddlePPYOLOEDetect",
    "klygo.models.detection.PaddlePPYOLOEDetect": "klygo.models.detection.detectors.paddle_ppyoloe.PaddlePPYOLOEDetect",
    "klygo.models.detection.detectors.paddle_ppyoloe.PaddlePPYOLOEDetect": "klygo.models.detection.detectors.paddle_ppyoloe.PaddlePPYOLOEDetect",
    "TensorFlowSSDMobileNetV2Detect": "klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2.TensorFlowSSDMobileNetV2Detect",
    "klygo.models.detection.TensorFlowSSDMobileNetV2Detect": "klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2.TensorFlowSSDMobileNetV2Detect",
    "klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2.TensorFlowSSDMobileNetV2Detect": "klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2.TensorFlowSSDMobileNetV2Detect",
    "MMDetRTMDetDetect": "klygo.models.detection.detectors.mmdet_rtmdet.MMDetRTMDetDetect",
    "klygo.models.detection.MMDetRTMDetDetect": "klygo.models.detection.detectors.mmdet_rtmdet.MMDetRTMDetDetect",
    "klygo.models.detection.detectors.mmdet_rtmdet.MMDetRTMDetDetect": "klygo.models.detection.detectors.mmdet_rtmdet.MMDetRTMDetDetect",
    "Detectron2FasterRCNNDetect": "klygo.models.detection.detectors.detectron2_faster_rcnn.Detectron2FasterRCNNDetect",
    "klygo.models.detection.Detectron2FasterRCNNDetect": "klygo.models.detection.detectors.detectron2_faster_rcnn.Detectron2FasterRCNNDetect",
    "klygo.models.detection.detectors.detectron2_faster_rcnn.Detectron2FasterRCNNDetect": "klygo.models.detection.detectors.detectron2_faster_rcnn.Detectron2FasterRCNNDetect",
    "DFineDetect": "klygo.models.detection.detectors.keras_hub_dfine.DFineDetect",
    "klygo.models.detection.DFineDetect": "klygo.models.detection.detectors.keras_hub_dfine.DFineDetect",
    "klygo.models.detection.detectors.keras_hub_dfine.DFineDetect": "klygo.models.detection.detectors.keras_hub_dfine.DFineDetect",
    "Detector": Detector,
    "GroundingDinoDetect": "klygo.models.detection.detectors.huggingface_grounding_dino.GroundingDinoDetect",
    "YOLODetect": "klygo.models.detection.detectors.ultralytics_yolo.YOLODetect",
    "YOLOWorldDetect": "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorldDetect",
    "LocateAnythingDetect": "klygo.models.detection.detectors.huggingface_locate_anything.LocateAnythingDetect",
    "FasterRCNNDetect": "klygo.models.detection.detectors.torchvision_faster_rcnn.FasterRCNNDetect",
    "klygo.models.detection.Detector": Detector,
    "klygo.models.detection.base.Detector": Detector,
    "klygo.models.detection.GroundingDinoDetect": "klygo.models.detection.detectors.huggingface_grounding_dino.GroundingDinoDetect",
    "klygo.models.detection.YOLODetect": "klygo.models.detection.detectors.ultralytics_yolo.YOLODetect",
    "klygo.models.detection.YOLOWorldDetect": "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorldDetect",
    "klygo.models.detection.LocateAnythingDetect": "klygo.models.detection.detectors.huggingface_locate_anything.LocateAnythingDetect",
    "klygo.models.detection.FasterRCNNDetect": "klygo.models.detection.detectors.torchvision_faster_rcnn.FasterRCNNDetect",
    "klygo.models.detection.detectors.huggingface_grounding_dino.GroundingDinoDetect": "klygo.models.detection.detectors.huggingface_grounding_dino.GroundingDinoDetect",
    "klygo.models.detection.detectors.ultralytics_yolo.YOLODetect": "klygo.models.detection.detectors.ultralytics_yolo.YOLODetect",
    "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorldDetect": "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorldDetect",
    "klygo.models.detection.detectors.huggingface_locate_anything.LocateAnythingDetect": "klygo.models.detection.detectors.huggingface_locate_anything.LocateAnythingDetect",
    "klygo.models.detection.detectors.torchvision_faster_rcnn.FasterRCNNDetect": "klygo.models.detection.detectors.torchvision_faster_rcnn.FasterRCNNDetect",
}

_REGISTRY_CACHE: Optional[Dict[str, Any]] = None


def _get_registry() -> Dict[str, Any]:
    """Load and cache ``models.json`` in memory for O(1) registry lookups."""
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is None:
        current_dir = files.parent(files.resolve(__file__))
        models_json_path = files.join(current_dir, "models.json")
        _REGISTRY_CACHE = files.load(models_json_path, verbose=False)
    return _REGISTRY_CACHE


def _resolve_class(class_path: str) -> Any:
    """Dynamically resolve a model wrapper class from an import path."""
    if not isinstance(class_path, str) or not class_path.strip():
        raise ValueError(
            "Model metadata must define a non-empty 'class' import path."
        )
    if class_path in CLASS_MAPPING:
        target = CLASS_MAPPING[class_path]
        if not isinstance(target, str):
            return target
        module_path, class_name = target.rsplit(".", 1)
        return getattr(importlib.import_module(module_path), class_name)

    if "." in class_path:
        try:
            module_path, class_name = class_path.rsplit(".", 1)
            mod = importlib.import_module(module_path)
            return getattr(mod, class_name)
        except (ImportError, AttributeError):
            pass

    raise KeyError(
        f"Model class '{class_path}' does not exist or cannot be loaded. Supported classes: {list(CLASS_MAPPING.keys())}"
    )


def _normalize_model_name(name: Any) -> Any:
    """Normalize whitespace and path separators without removing backend namespaces."""
    if isinstance(name, os.PathLike):
        name = str(name)
    if not isinstance(name, str):
        return name
    return name.strip().replace("\\", "/")


@lru_cache(maxsize=128)
def _resolve(name: Any) -> Optional[Dict[str, Any]]:
    """Resolve a registered model identifier or wildcard pattern with an LRU cache."""
    if isinstance(name, os.PathLike):
        name = str(name)
    normalized = _normalize_model_name(name) if isinstance(name, (str, os.PathLike)) else name
    registry = _get_registry()
    entry = registry.get(normalized) or registry.get(name)
    if entry and "option" not in entry:
        return dict(entry)

    lookup_names = [normalized] if normalized == name else [normalized, name]
    for lookup in lookup_names:
        for pattern, base_entry in registry.items():
            if fnmatch.fnmatch(str(lookup), pattern):
                entry = dict(base_entry)
                option = entry.pop("option", {})
                for key, override_cfg in option.items():
                    if key == str(lookup):
                        override = dict(override_cfg)
                        if "details" in override:
                            merged_details = dict(entry.get("details", {}))
                            merged_details.update(dict(override.pop("details")))
                            entry["details"] = merged_details
                        entry.update(override)
                        break

                if option and lookup not in option:
                    continue

                num_params = entry.get(
                    "num_params",
                    dict(entry.get("details", {})).get("num_params"),
                )
                if num_params is None:
                    continue

                return entry

    if isinstance(name, (str, os.PathLike)):
        name_str = str(name).strip()
        lower_name = name_str.lower()
        if lower_name.endswith(".pt") and not lower_name.endswith(
            ("-seg.pt", "-cls.pt", "-pose.pt", "-obb.pt")
        ):
            return {
            "class": "klygo.models.detection.YOLODetect",
            "details": {
                "backend": "Ultralytics",
                "library": "ultralytics",
                "name": "YOLO",
                "num_params": "Custom",
                "task": "Object-Detection",
            },
            "flags": {"model": False, "post": True},
            "model": {"weights": name_str, "device": None, "dtype": None},
            "model_id": name_str,
            "post": {"iou": 0.7, "threshold": 0.25},
            "priority": {
                "model": [
                    "weights",
                    "device",
                    "imgsz",
                    "dtype",
                    "classes",
                    "max_det",
                    "nms",
                    "agnostic_nms",
                ],
                "post": ["threshold", "iou"],
            },
        }

    return None


def _instantiate(
    entry: Mapping[str, Any],
    *,
    source_id: Any,
    overrides: Mapping[str, Any],
    env: Any = None,
) -> BaseModel:
    """Configure one metadata entry, validate environment, and instantiate its class."""
    from ._environment import resolve_and_validate_environment

    env_info = resolve_and_validate_environment(entry, source_id=source_id, env=env)
    model_id = entry.get("model_id") or source_id
    configured = configure(
        str(model_id),
        metadata=entry,
        **dict(overrides),
    )
    from ._checkpoint_run import resolve_run

    resolve_run(configured)
    status = str(configured.get("status") or (configured.get("details") or {}).get("status") or "active")
    if status == "deprecated":
        replacement = configured.get("replacement") or (configured.get("details") or {}).get("replacement")
        hint = f" Use '{replacement}' instead." if replacement else ""
        warnings.warn(
            f"Model '{model_id}' is marked deprecated and is no longer actively maintained.{hint}",
            DeprecationWarning,
            stacklevel=2,
        )
    cls = _resolve_class(configured.get("class"))
    inst = cls(metadata=configured)
    inst._env_info = env_info
    return inst


def load(
    model: Union[str, Any],
    *,
    device=None,
    dtype=None,
    device_map=None,
    env: Any = None,
    **kwargs,
) -> BaseModel:
    """Load a model from metadata or a model source.

    ``model`` may be an existing :class:`BaseModel`, a metadata mapping, a
    loaded :class:`klygo.config.Config`, an exported model JSON file, a
    registered model name, or an in-memory module exposing ``parameters()``.
    Read other configuration formats with :mod:`klygo.config` first.

    Keyword arguments override parameter groups declared by the resolved
    metadata. A local weights directory is resolved to its native best/last
    checkpoint and accompanying training config before backend loading.
    Priority parameters keep their original names; all other
    parameters use ``<group>_<name>`` or an explicit group mapping.

    Parameters
    ----------
    model : object
        Model source or metadata definition.
    **kwargs : object
        Parameter overrides resolved according to the metadata's ``priority``
        declaration.

    Returns
    -------
    BaseModel
        The loaded model wrapper.

    Raises
    ------
    TypeError
        If ``model`` is a non-JSON configuration file path instead of loaded
        metadata.
    ValueError
        If the source cannot be resolved, its class is missing, or an override
        does not map to a declared parameter group.
    """
    for name, value in (("device", device), ("dtype", dtype), ("device_map", device_map)):
        if value is not None:
            if name in kwargs.get("model", {}) or f"model_{name}" in kwargs:
                raise ValueError(f"Specify {name} only once")
            kwargs[name] = value

    # 0. Return an existing BaseModel wrapper directly
    if isinstance(model, BaseModel):
        if any(value is not None for value in (device, dtype, device_map)) or env is not None:
            raise ValueError("Use the native model API to change an existing wrapper")
        return model

    # 0.1. Accept a Box, Config object, or metadata mapping directly
    if isinstance(model, Box):
        model = model.to_dict()

    from klygo.config import Config

    if isinstance(model, Config):
        data = model.to_dict()
        if not data:
            data = model.read(verbose=False).to_dict()
        model = data
    if isinstance(model, Mapping):
        entry = dict(model)
        return _instantiate(
            entry,
            source_id=entry.get("model_id") or "custom-model",
            overrides=kwargs,
            env=env,
        )

    try:
        import torch.nn as nn
        is_torch_module = isinstance(model, nn.Module)
    except Exception:
        is_torch_module = False

    if is_torch_module or (not isinstance(model, (str, os.PathLike)) and hasattr(model, "parameters")):
        model_cls_name = f"{model.__class__.__module__}.{model.__class__.__qualname__}" if hasattr(model, "__class__") else "CustomModule"
        num_params = "Custom"
        if hasattr(model, "parameters"):
            try:
                num_params = sum(p.numel() for p in model.parameters())
            except Exception:
                pass

        final_metadata = {
            "class": "klygo.models.detection.Detector",
            "model_id": getattr(model, "name", getattr(model, "__name__", model_cls_name)),
            "environment_profile": None,
            "details": {
                "name": model_cls_name,
                "task": getattr(model, "task", "Object-Detection"),
                "backend": "PyTorch (In-Memory)",
                "library": "torch",
                "num_params": num_params,
            },
            "flags": {"model": False, "post": True},
            "model": dict(kwargs),
            "post": {},
            "priority": {},
        }
        inst = Detector(metadata=final_metadata)
        from ._environment import resolve_and_validate_environment

        inst._env_info = resolve_and_validate_environment(
            final_metadata,
            source_id=final_metadata["model_id"],
            env=env,
        )
        if device_map is not None:
            raise ValueError("In-memory modules do not support device_map")
        move = {}
        if device is not None:
            move["device"] = device
        if dtype is not None:
            import torch
            move["dtype"] = getattr(torch, dtype.removeprefix("torch.")) if isinstance(dtype, str) else dtype
        if move:
            model.to(**move)
        inst.model = model
        inst.state = "READY"
        return inst

    entry = None

    if files.is_file(model) and files.extension(model).lower() == ".json":
        exported = files.load(model, verbose=False)
        required = {"class", "model_id", "details", "flags"}
        if not isinstance(exported, Mapping) or not required.issubset(exported):
            raise ValueError(
                "models.load() only accepts JSON files created by "
                "models.export() or model.export()."
            )
        entry = dict(exported)
    elif files.is_file(model) and files.extension(model).lower() in {
        ".yaml", ".yml", ".toml"
    }:
        raise TypeError(
            "models.load() only reads exported model JSON files; "
            "pass config.load(path) or Config(path).read()"
        )

    if files.is_dir(model):
        raise ValueError("models.load() does not accept directory paths.")

    # 1. Look up in the built-in model registry
    if entry is None:
        entry = _resolve(model)

    if entry is None:
        raise ValueError(
            f"Model '{model}' does not exist in registry."
        )

    # 2. Route all resolved sources through configure -> instantiate
    return _instantiate(
        entry,
        source_id=model,
        overrides=kwargs,
        env=env,
    )


def export(
    model: Union[str, os.PathLike[str]],
    output_path: Union[str, os.PathLike[str]] = "config.json",
    *,
    overwrite: bool = False,
    **kwargs,
) -> None:
    """Export a registered model configuration without loading its weights.

    Parameters
    ----------
    model : str or os.PathLike[str]
        Any registered model name accepted by :func:`load`.
    output_path : str or os.PathLike[str], default="config.json"
        Destination JSON file.
    overwrite : bool, default=False
        Allow an existing destination to be replaced.
    **kwargs : object
        Parameter overrides resolved against the registry metadata.

    Returns
    -------
    None

    Raises
    ------
    FileExistsError
        If the destination exists and overwrite is disabled.
    ValueError
        If the model is not registered or the destination is not JSON.
    """
    entry = _resolve(model)
    if entry is None:
        raise ValueError(f"Model '{model}' does not exist in registry.")

    configured = configure(
        str(entry.get("model_id") or model),
        metadata=entry,
        **kwargs,
    )
    output_path = files.path(output_path)
    if files.extension(output_path).lower() != ".json":
        raise ValueError("Model configuration export requires a .json file.")
    files.save(
        output_path,
        configured.to_dict(),
        overwrite=overwrite,
        verbose=False,
    )

def configure(
    model_id: str,
    metadata: Optional[Mapping[str, Any]] = None,
    flags: Optional[Union[Mapping[str, bool], Sequence[str]]] = None,
    priority: Optional[Mapping[str, Any]] = None,
    details: Optional[Mapping[str, Any]] = None,
    implementation: Optional[Union[type, str]] = None,
    **kwargs,
) -> Box:
    """Bind a model identifier and parameter overrides to model metadata.

    Parameters
    ----------
    model_id : str
        Local path, hub identifier, or other identifier consumed by the model
        implementation.
    metadata : mapping, optional
        Definition created by :func:`klygo.models.metadata`. Legacy metadata
        containing a ``config`` wrapper is normalized automatically.
    flags : mapping of str to bool or sequence of str, optional
        Explicit parameter-group schema. Boolean values control predict-time
        overrides; configuration and loading may initialize every group.
    priority : mapping, optional
        Unprefixed parameter names grouped by their destination flag.
    details : mapping, optional
        Descriptive model information. The required fields are ``name``,
        ``task``, ``backend``, and ``library``.
    implementation : type, str, or None, optional
        Model implementation class or import path. It is serialized under the
        ``class`` key so the configured metadata can be passed to
        :func:`models.load`.
    **kwargs : object
        Parameter overrides. Priority names are unprefixed; other names use
        ``<group>_<parameter>`` or an explicit group mapping.

    Returns
    -------
    box.Box
        Independent, serializable metadata supporting both attribute and
        mapping access.

    Examples
    --------
    >>> group_flags = models.flags("model", "post")
    >>> definition = models.metadata(
    ...     details=models.details(
    ...         name="My detector",
    ...         task="Object-Detection",
    ...         backend="Custom",
    ...         library="custom",
    ...     ),
    ...     flags=group_flags,
    ...     priority=models.priority(
    ...         group_flags,
    ...         post=("threshold",),
    ...     ),
    ... )
    >>> result = models.configure(
    ...     "weights.pt", metadata=definition, threshold=0.4
    ... )
    >>> result.post.threshold
    0.4
    """
    base = utils.normalize_metadata(metadata)
    if flags is not None:
        base["flags"] = utils.normalize_flags(flags)
    if not utils.parameter_groups(base):
        # Backward-compatible default for callers that have not supplied a
        # metadata definition yet. New code should declare its actual groups.
        base.update({"model": {}, "processor": {}, "post": {}})
    if "flags" in base:
        base["flags"] = utils.normalize_flags(base["flags"])
    else:
        base["flags"] = {
            name: True for name in utils.parameter_groups(base)
        }
    base["model_id"] = str(model_id)
    if priority is not None:
        base["priority"] = utils.normalize_priority(
            utils.parameter_groups(base),
            priority,
        )
    if details is not None:
        from .metadata import metadata as build_metadata

        validated = build_metadata(
            base["flags"],
            base.get("priority"),
            details,
        )
        base["details"] = validated["details"]
    if implementation is not None:
        base["class"] = utils.normalize_implementation(implementation)
    else:
        base.setdefault("class", None)
    base.setdefault("details", None)
    base.setdefault("priority", None)
    return utils.resolve_metadata(base, kwargs)

def get_backend() -> str:
    """Return the configured backend, or ``"auto"`` when unset."""
    return os.environ.get("KLYGO_BACKEND", "auto")
