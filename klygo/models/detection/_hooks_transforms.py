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


def _normalize_names(names: Mapping[int, str] | Sequence[str]) -> dict[int, str]:
    if isinstance(names, Mapping):
        return {int(k): str(v) for k, v in names.items()}
    return {idx: str(v) for idx, v in enumerate(names)}


# Transforms


class ProcessorTransform:
    """Call a supplied native processor or Compose with its original signature.

    Useful for custom Hugging Face, TensorFlow, Keras or Ultralytics workflows.
    No image conversion, tensor casting or output reconstruction is performed.
    Existing wrappers with native preprocessing need not use this hook.
    """

    def __init__(self, *, processor: Any):
        if not callable(processor):
            raise TypeError("processor must be callable")
        self.processor = processor

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.processor(*args, **kwargs)


class TorchvisionTransform(ProcessorTransform):
    """Apply a supplied image transform or Compose to each RGB PIL image.

    The processor must return CHW tensors in [0, 1] for Torchvision detection.
    Resize and normalization remain inside the detector's native transform.
    """

    def __call__(self, images: Sequence[Any]) -> list[Any]:
        return [
            self.processor(image if image.mode == "RGB" else image.convert("RGB"))
            for image in images
        ]


class Detectron2Transform:
    """Apply a native augmentation or HWC callable/Compose and retain source size.

    Input images are RGB. The processor receives HWC pixels in ``input_format``
    and returns HWC pixels, or exposes Detectron2's get_transform/apply_image API.
    Custom geometry must match the model's size-based coordinate restoration.
    """

    def __init__(self, *, processor: Any, input_format: str = "BGR"):
        if input_format not in ("RGB", "BGR"):
            raise ValueError("input_format must be RGB or BGR")
        if not callable(processor) and not callable(
            getattr(processor, "get_transform", None)
        ):
            raise TypeError("processor must be callable or expose get_transform")
        self.processor = processor
        self.input_format = input_format

    def __call__(self, images: Sequence[Any]) -> list[dict[str, Any]]:
        records = []
        for image in images:
            pixels = np.asarray(
                image.convert("RGB") if hasattr(image, "convert") else image
            )
            if pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError(
                    "Detectron2Transform requires RGB HWC images with three channels"
                )
            height, width = pixels.shape[:2]
            pixels = np.array(
                pixels[:, :, ::-1] if self.input_format == "BGR" else pixels, copy=True
            )
            if callable(getattr(self.processor, "get_transform", None)):
                pixels = self.processor.get_transform(pixels).apply_image(pixels)
            else:
                pixels = self.processor(pixels)
            records.append(
                {
                    "image": np.ascontiguousarray(pixels.transpose(2, 0, 1)),
                    "height": height,
                    "width": width,
                }
            )
        return records


class MMDetectionTransform(ProcessorTransform):
    """Run a supplied ndarray pipeline ending with PackDetInputs on RGB images.

    The native pipeline owns resize and metadata. Inputs are converted to BGR;
    the model's test_step retains ownership of data_preprocessor.
    """

    def __call__(
        self, images: Sequence[Any], *, text: Any = None, custom_entities: bool = False
    ) -> list[dict[str, Any]]:
        records = []
        for index, image in enumerate(images):
            pixels = np.asarray(
                image.convert("RGB") if hasattr(image, "convert") else image
            )
            if pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError(
                    "MMDetectionTransform requires RGB HWC images with three channels"
                )
            data = {"img": np.array(pixels[:, :, ::-1], copy=True), "img_id": index}
            if text is not None:
                data.update(text=text, custom_entities=custom_entities)
            packed = self.processor(data)
            if packed is None:
                raise ValueError(
                    "MMDetection test pipeline discarded an inference image"
                )
            records.append(packed)
        return records


class ImageBatchTransform(ProcessorTransform):
    """Process RGB images into the standard float32 NHWC batch in [0, 1].

    Configure resize and scaling in the supplied processor or Compose. This
    hook validates the result instead of guessing pixel range or layout.
    """

    def __call__(self, images: Sequence[Any]) -> np.ndarray:
        batch = np.stack(
            [np.asarray(self.processor(image.convert("RGB"))) for image in images]
        ).astype(np.float32, copy=False)
        if batch.ndim != 4 or batch.shape[-1] != 3 or min(batch.shape) == 0:
            raise ValueError("ImageBatchTransform requires a non-empty RGB NHWC batch")
        if not np.isfinite(batch).all() or (batch < 0).any() or (batch > 1).any():
            raise ValueError(
                "ImageBatchTransform processor must return pixels in [0, 1]"
            )
        return batch


class TorchImageBatchTransform(ImageBatchTransform):
    """Apply a supplied RGB PIL-to-CHW processor and return native float32 NHWC.

    A Torchvision transform or Compose owns tensor conversion, resize and scale.
    """

    def __call__(self, images: Sequence[Any]) -> Any:
        import torch

        if not images:
            raise ValueError("TorchImageBatchTransform requires at least one image")

        batch = torch.stack(
            [self.processor(image.convert("RGB")) for image in images]
        ).permute(0, 2, 3, 1)
        if batch.ndim != 4 or batch.shape[-1] != 3 or min(batch.shape) == 0:
            raise ValueError("TorchImageBatchTransform requires a non-empty RGB NHWC batch")
        if (
            batch.dtype != torch.float32
            or not torch.isfinite(batch).all()
            or (batch < 0).any()
            or (batch > 1).any()
        ):
            raise ValueError(
                "TorchImageBatchTransform processor must return float32 pixels in [0, 1]"
            )
        return batch


class KerasImageBatchTransform(ImageBatchTransform):
    """Apply an external Keras/tf.keras processor and keep its native NHWC tensors."""

    def __call__(self, images: Sequence[Any]) -> Any:
        import keras

        if not images:
            raise ValueError("KerasImageBatchTransform requires at least one image")

        batch = keras.ops.stack(
            [
                self.processor(
                    keras.ops.convert_to_tensor(np.asarray(image.convert("RGB")), dtype="float32")
                )
                for image in images
            ]
        )
        if len(batch.shape) != 4 or batch.shape[-1] != 3 or min(batch.shape) == 0:
            raise ValueError("KerasImageBatchTransform requires a non-empty RGB NHWC batch")
        if (
            keras.backend.standardize_dtype(batch.dtype) != "float32"
            or not bool(keras.ops.all(keras.ops.isfinite(batch)))
            or bool(keras.ops.any(batch < 0))
            or bool(keras.ops.any(batch > 1))
        ):
            raise ValueError(
                "KerasImageBatchTransform processor must return float32 pixels in [0, 1]"
            )
        return batch


class KerasImageTransform(ProcessorTransform):
    """Call an external NHWC processor and expose resize geometry for output hooks.

    ``image_size`` is (height, width). Configure stretching and any pixel
    preprocessing in the supplied callable or native composition pipeline.
    """

    crop_to_aspect_ratio = False
    pad_to_aspect_ratio = False

    def __init__(self, image_size: Sequence[int], *, processor: Any):
        super().__init__(processor=processor)
        self.image_size = tuple(image_size)
        if len(self.image_size) != 2 or any(
            not isinstance(size, int) or isinstance(size, bool) or size <= 0
            for size in self.image_size
        ):
            raise ValueError("image_size must contain two positive integers")


class TFDetectionTransform:
    """Convert RGB sources and apply an optional external tf.keras processor.

    With no processor, preserve source dtype and pixel values for SavedModels
    whose preprocessing is already inside the exported graph. A processor takes
    one HWC tensor, so native resizing layers can handle mixed source dimensions.
    """

    def __init__(self, *, processor: Any = None):
        if processor is not None and not callable(processor):
            raise TypeError("processor must be callable")
        self.processor = processor

    def __call__(self, images: Sequence[Any]) -> Any:
        import tensorflow as tf

        if not images:
            raise ValueError("TFDetectionTransform requires at least one image")
        tensors = []
        for image in images:
            pixels = np.asarray(image.convert("RGB")) if hasattr(image, "convert") else image
            tensor = tf.convert_to_tensor(pixels)
            out = self.processor(tensor) if self.processor is not None else tensor
            if not isinstance(out, tf.Tensor):
                if hasattr(out, "detach"):
                    out = out.detach()
                if hasattr(out, "cpu"):
                    out = out.cpu()
                out = tf.convert_to_tensor(np.asarray(out))
            tensors.append(out)
        return tf.stack(tensors)


class PaddleDetectionTransform:
    """Transform RGB images using externally configured sample and batch pipelines.

    Pass native Compose and BatchCompose objects as ``sample_pipeline`` and
    ``batch_pipeline``. The caller owns their configuration.
    For deployment, ``preprocess(image)`` returns a CHW array and metadata with
    ``im_shape`` and ``scale_factor``; optional ``batch_pipeline`` owns collation.
    """

    def __init__(
        self,
        *,
        sample_pipeline: Any = None,
        batch_pipeline: Any = None,
        preprocess: Any = None,
    ):
        if (sample_pipeline is None) == (preprocess is None):
            raise ValueError("Supply either sample_pipeline or preprocess")
        if not callable(sample_pipeline if sample_pipeline is not None else preprocess):
            raise TypeError("Sample preprocessing must be callable")
        if batch_pipeline is not None and not callable(batch_pipeline):
            raise TypeError("batch_pipeline must be callable")
        self.sample_pipeline = sample_pipeline
        self.batch_pipeline = batch_pipeline
        self.preprocess = preprocess

    def __call__(self, images: Sequence[Any]) -> dict[str, Any]:
        if not len(images):
            raise ValueError("PaddleDetectionTransform requires at least one image")
        pixels, infos = [], []
        for image in images:
            rgb = np.asarray(
                image.convert("RGB") if hasattr(image, "convert") else image
            )
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(
                    "PaddleDetectionTransform requires RGB HWC images with three channels"
                )
            rgb = np.array(rgb, copy=True)
            if self.sample_pipeline is not None:
                # RGB is already decoded; supply Decode's shape/scale metadata.
                info = self.sample_pipeline(
                    {
                        "image": rgb,
                        "h": rgb.shape[0],
                        "w": rgb.shape[1],
                        "im_shape": np.asarray(rgb.shape[:2], dtype=np.float32),
                        "scale_factor": np.ones(2, dtype=np.float32),
                    }
                )
                array = info["image"]
            else:
                array, info = self.preprocess(rgb)
            array = np.asarray(array, dtype=np.float32)
            if array.ndim != 3 or array.shape[0] != 3:
                raise ValueError(
                    "PaddleDetection preprocess must return a three-channel CHW array"
                )
            pixels.append(array)
            infos.append(info)
        if self.batch_pipeline is not None:
            feeds = self.batch_pipeline(
                [
                    {**info, "image": array}
                    for array, info in zip(pixels, infos, strict=True)
                ]
            )
        else:
            feeds = self._deployment_batch(pixels, infos)
        return feeds

    @staticmethod
    def _deployment_batch(pixels, infos):
        """Pad CHW arrays when deployment preprocessing has no native batch pipeline."""
        height = max(array.shape[1] for array in pixels)
        width = max(array.shape[2] for array in pixels)
        batch = np.zeros((len(pixels), 3, height, width), dtype=np.float32)
        for index, array in enumerate(pixels):
            batch[index, :, : array.shape[1], : array.shape[2]] = array
        return {
            "image": batch,
            "im_shape": np.asarray(
                [info["im_shape"] for info in infos], dtype=np.float32
            ),
            "scale_factor": np.asarray(
                [info["scale_factor"] for info in infos], dtype=np.float32
            ),
        }


