"""Transform, input, prompt, and output hooks for object detection models."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
import re
from typing import Any, Optional

import numpy as np

from klygo import validators
from .functional import (
    convert_boxes,
    source_size,
    dequantize_boxes,
    normalize_prompt,
    resolve_labels,
    scale_boxes,
    to_numpy,
    validate_boxes,
)
from .results import build_detections




def _torch_model_device_dtype(model: Any) -> tuple[Any, Any]:
    import torch

    if model is not None and hasattr(model, "parameters"):
        try:
            param = next(model.parameters())
            return param.device, param.dtype
        except StopIteration:
            pass
    dev = getattr(model, "device", "cpu") if model is not None else "cpu"
    dtype = (
        getattr(model, "dtype", torch.float32) if model is not None else torch.float32
    )
    return torch.device(dev), dtype


class TorchvisionInput:
    """Move transformed CHW tensors to the model's current device and dtype."""

    def __call__(
        self,
        tensors: Sequence[Any],
        *,
        model: Any = None,
        device: Any = None,
        dtype: Any = None,
    ) -> list[Any]:
        import torch

        if device is None or dtype is None:
            m_dev, m_dtype = _torch_model_device_dtype(model)
            device = device or m_dev
            dtype = dtype or m_dtype
        return [
            tensor.to(device=torch.device(device), dtype=dtype) for tensor in tensors
        ]


class TorchImageInput:
    """Convert a numeric NHWC batch to NCHW on a native Torch model's device/dtype."""

    def __call__(self, batch: Any, *, model: Any) -> Any:
        import torch

        device, dtype = _torch_model_device_dtype(model)
        return torch.as_tensor(batch).permute(0, 3, 1, 2).to(device=device, dtype=dtype)


class KerasImageInput:
    """Stack source images or preserve/cast an existing native Keras batch."""

    def __init__(self, *, dtype: str = "float32") -> None:
        self.dtype = dtype

    @contextmanager
    def inference_context(self, model: Any):
        """Place inputs with native model variables; disable Torch gradient recording."""
        import keras

        scope = nullcontext()
        inference = nullcontext()
        if keras.backend.backend() == "torch":
            import torch

            inference = torch.no_grad()
            if hasattr(model, "parameters"):
                param = next(model.parameters(), None)
                if param is not None:
                    scope = keras.device(str(param.device))
        elif keras.backend.backend() == "tensorflow":
            variable = next(iter(getattr(model, "variables", ())), None)
            if variable is not None:
                scope = keras.device(variable.value.device)
        with scope, inference:
            yield

    def __call__(self, images: Any, *, dtype: Optional[str] = None) -> Any:
        import keras

        target_dtype = dtype or self.dtype
        batch = (
            np.stack([np.asarray(image) for image in images])
            if isinstance(images, (list, tuple))
            else images
        )
        return keras.ops.convert_to_tensor(batch, dtype=target_dtype)


class Detectron2Input:
    """Convert transformed CHW records to tensors on the model's device/dtype."""

    def __call__(
        self, records: Sequence[Mapping[str, Any]], *, model: Any
    ) -> list[dict[str, Any]]:
        import torch

        device, dtype = _torch_model_device_dtype(model)
        return [
            {
                **record,
                "image": torch.as_tensor(record["image"]).to(
                    device=device, dtype=dtype
                ),
            }
            for record in records
        ]


class MMDetectionInput:
    """Collate pipeline records without changing native inputs or data samples."""

    def __call__(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "inputs": [record["inputs"] for record in records],
            "data_samples": [record["data_samples"] for record in records],
        }


class TFDetectionInput:
    """Pack native NHWC tensors to match a SavedModel TensorSpec.

    Supply resize/normalization through TFDetectionTransform before this hook.
    ``input_name`` selects keyword invocation of the signature. Source-image
    lists are also accepted for direct input packing without preprocessing.
    """

    def __init__(self, *, spec: Any, input_name: Optional[str] = None):
        self.spec = spec
        self.input_name = input_name

    def __call__(self, images: Any) -> Any:
        import tensorflow as tf

        if isinstance(images, (list, tuple)):
            images = tf.stack(
                [
                    tf.convert_to_tensor(
                        np.asarray(image.convert("RGB")) if hasattr(image, "convert") else image
                    )
                    for image in images
                ]
            )
        tensor = tf.cast(tf.convert_to_tensor(images), self.spec.dtype)
        tensor = tf.ensure_shape(tensor, self.spec.shape)
        return {self.input_name: tensor} if self.input_name is not None else tensor


class PaddleDetectionInput:
    """Convert a transformed NumPy batch to tensors on the model's current place."""

    def __call__(self, batch: Mapping[str, Any], *, model: Any) -> dict[str, Any]:
        import paddle

        parameter = next(iter(model.parameters()), None)
        place = parameter.place if parameter is not None else None
        tensors = {name: paddle.to_tensor(value, place=place) for name, value in batch.items()}
        dtype = getattr(parameter, "dtype", None)
        if dtype is not None and "image" in tensors:
            tensors["image"] = tensors["image"].astype(dtype)
        return tensors


class HuggingFaceTensorInput:
    """Cast Hugging Face ``BatchFeature`` / dict tensors while preserving integer tokens."""

    def model_device_dtype(self, model: Any) -> tuple[Any, Any]:
        return _torch_model_device_dtype(model)

    @contextmanager
    def inference_context(self, device: Any, dtype: Any):
        """Run inference with autocast for CUDA models using reduced precision."""
        import torch

        autocast = (
            torch.amp.autocast("cuda", dtype=dtype)
            if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            yield

    def sync(self, tensor: Any, target_device: Any) -> Any:
        import torch

        if (
            isinstance(tensor, torch.Tensor)
            and hasattr(target_device, "type")
            and tensor.device != target_device
        ):
            return tensor.to(target_device, non_blocking=(target_device.type == "cuda"))
        return tensor

    def __call__(
        self,
        inputs: Any,
        *,
        model: Any = None,
        device: Any = None,
        dtype: Any = None,
    ) -> Any:
        import torch

        if device is None or dtype is None:
            m_dev, m_dtype = _torch_model_device_dtype(model)
            device = device or m_dev
            dtype = dtype or m_dtype
        dev = torch.device(device)
        is_cpu = dev.type == "cpu"
        is_cuda = dev.type == "cuda"
        target_float = (
            torch.float32
            if is_cpu or dtype not in (torch.float16, torch.bfloat16)
            else dtype
        )

        if hasattr(inputs, "keys"):
            for key in list(inputs.keys()):
                val = inputs[key]
                if not isinstance(val, torch.Tensor):
                    continue
                if val.is_floating_point():
                    inputs[key] = val.to(
                        device=dev, dtype=target_float, non_blocking=is_cuda
                    )
                else:
                    inputs[key] = val.to(device=dev, non_blocking=is_cuda)
        return inputs


