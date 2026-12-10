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


# Inputs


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


# Prompts


class ClassPrompt:
    """Resolve class prompts case-insensitively by default, preserving native IDs."""

    def __init__(self, *, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive

    def normalize(self, prompt: Any) -> Optional[list[str | int]]:
        """Normalize names or integer IDs without changing vocabulary spelling."""
        if prompt is None:
            return None
        if isinstance(prompt, str):
            items = [part.strip() for part in re.split(r"[.,]+", prompt) if part.strip()]
        elif isinstance(prompt, (int, np.integer)) and not isinstance(prompt, bool):
            items = [prompt]
        elif isinstance(prompt, Sequence) and not isinstance(prompt, (bytes, bytearray)):
            items = list(prompt)
        else:
            raise TypeError("ClassPrompt requires a class name, ID, or sequence of names/IDs")
        if not items:
            raise ValueError("ClassPrompt must not be empty")
        normalized = []
        for item in items:
            if isinstance(item, bool) or not isinstance(item, (str, int, np.integer)):
                raise TypeError("ClassPrompt entries must be strings or integers, not bool")
            if isinstance(item, str):
                value = re.sub(r"[.\s]+$", "", item.strip())
                if not self.case_sensitive:
                    value = value.lower()
            else:
                value = int(item)
            if isinstance(value, str) and not value:
                raise ValueError("ClassPrompt labels must not be empty")
            if value not in normalized:
                normalized.append(value)
        return normalized

    def __call__(
        self,
        prompt: Any,
        *,
        names: Mapping[int, str] | Sequence[str],
    ) -> Optional[list[int]]:
        items = self.normalize(prompt)
        if items is None:
            return None
        name_map = _normalize_names(names)
        label_to_id = {
            label if self.case_sensitive else label.lower(): cid for cid, label in name_map.items()
        }
        class_ids, unknown = [], []
        for item in items:
            if isinstance(item, int):
                cid = item if item in name_map else None
            else:
                cid = label_to_id.get(item if self.case_sensitive else item.lower())
            if cid is None:
                unknown.append(item)
            elif cid not in class_ids:
                class_ids.append(cid)
        if unknown:
            raise ValueError(f"Unknown class labels/IDs: {unknown}")
        return class_ids

    def prepare(
        self,
        prompt: Any,
        *,
        names: Mapping[int, str] | Sequence[str],
    ) -> tuple[dict[int, str], Optional[list[int]]]:
        """Return selected names and their original IDs; None selects all."""
        name_map = _normalize_names(names)
        class_ids = self(prompt, names=name_map)
        selected = name_map if class_ids is None else {cid: name_map[cid] for cid in class_ids}
        return selected, class_ids


class TextPrompt:
    """Normalize open-vocabulary labels and prepare their ordered class vocabulary."""

    def __init__(self, *, allow_none: bool = False, deduplicate: bool = True) -> None:
        self.allow_none = allow_none
        self.deduplicate = deduplicate

    def normalize(self, prompt: Any) -> Optional[list[str]]:
        """Split string prompts, lowercase labels and apply the deduplication policy."""
        if isinstance(prompt, str):
            prompt = [part.strip() for part in re.split(r"[.,]+", prompt) if part.strip()]
        items = normalize_prompt(prompt, allow_none=self.allow_none, allow_empty=False)
        if items is None:
            return None
        labels = []
        for item in items:
            label = re.sub(r"[.\s]+$", "", item).lower()
            if label and (not self.deduplicate or label not in labels):
                labels.append(label)
        if not labels:
            raise ValueError("prompt must contain at least one label; use None to clear it")
        return labels

    def __call__(self, prompt: Any) -> Optional[list[str]]:
        return self.normalize(prompt)

    def prepare(
        self,
        prompt: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
    ) -> tuple[dict[int, str], Optional[list[str]]]:
        """Return prompt names first and normalized labels second.

        For an optional None prompt, use the supplied original vocabulary as-is.
        Without a default vocabulary, optional None returns an empty map and None.
        """
        labels = self(prompt)
        if labels is None:
            defaults = {} if names is None else _normalize_names(names)
            return defaults, list(defaults.values()) if names is not None else None
        return dict(enumerate(labels)), labels


class LocateAnythingPrompt(TextPrompt):
    """Normalize Locate Anything labels and format its per-label instruction."""

    def normalize(self, prompt: Any) -> list[str]:
        if not prompt:
            raise ValueError("Locate Anything requires a non-empty prompt")
        labels = super().normalize(prompt)
        if any("<" in label or ">" in label for label in labels):
            raise ValueError("Locate Anything labels must not contain model control tokens")
        return labels

    def format(self, label: str) -> str:
        """Create the instruction sent for one normalized label."""
        return f"Locate all the instances that matches the following description: {label}."


class GroundingPrompt(TextPrompt):
    """Prepare label IDs and formatted phrase grounding queries."""

    def __init__(
        self, *, separator: str = " . ", trailing_dot: bool = True, deduplicate: bool = True
    ) -> None:
        super().__init__(deduplicate=deduplicate)
        self.separator = separator
        self.trailing_dot = trailing_dot

    def normalize(self, prompt: Any) -> list[str]:
        if not prompt:
            raise ValueError("Grounding requires a non-empty text prompt")
        return super().normalize(prompt)

    def format(self, labels: list[str]) -> str:
        """Format normalized labels for the native grounding processor."""
        joined = self.separator.join(labels)
        if self.trailing_dot and not joined.endswith("."):
            joined = f"{joined}."
        return joined

    def __call__(self, prompt: Any) -> str:
        return self.format(self.normalize(prompt))

    def prepare(
        self,
        prompt: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
    ) -> tuple[dict[int, str], str]:
        """Return prompt names first and the formatted grounding text second."""
        labels = self.normalize(prompt)
        return dict(enumerate(labels)), self.format(labels)


class TaskPrompt:
    """Normalize task-driven VLM prompts into ``(task, text)`` pairs."""

    class_labels = False

    def __init__(self, *, default_task: str = "<OD>") -> None:
        self.default_task = default_task

    def __call__(self, prompt: Any) -> tuple[str, Optional[str]]:
        if prompt is None:
            return self.default_task, None
        if isinstance(prompt, str):
            task = prompt.strip()
            if not task:
                raise ValueError("TaskPrompt string must not be empty")
            return task, None
        if isinstance(prompt, Mapping):
            task = prompt.get("task")
            if not isinstance(task, str) or not task.strip():
                raise ValueError(
                    "TaskPrompt mapping must include a non-empty 'task' string"
                )
            text = prompt.get("text")
            if text is not None and not isinstance(text, str):
                raise TypeError("TaskPrompt 'text' must be a string or None")
            return task.strip(), None if text is None else text.strip()
        if (
            isinstance(prompt, Sequence)
            and not isinstance(prompt, (bytes, bytearray))
            and len(prompt) == 2
        ):
            task, text = prompt
            if not isinstance(task, str) or not task.strip():
                raise ValueError(
                    "TaskPrompt pair first element must be a non-empty task string"
                )
            if text is not None and not isinstance(text, str):
                raise TypeError(
                    "TaskPrompt pair second element must be a string or None"
                )
            return task.strip(), None if text is None else text.strip()
        raise TypeError(
            "TaskPrompt expects None, a task string, a (task, text) pair, or {'task': ..., 'text': ...}"
        )


class BoxReferencePrompt:
    """Validate and normalize reference images and exemplar boxes for visual prompting."""

    class_labels = False

    def __call__(self, prompt: Any) -> tuple[list[Any], list[list[list[float]]]]:
        if isinstance(prompt, Mapping):
            if "image" in prompt:
                ref_images = [prompt["image"]]
                raw_boxes = prompt.get("boxes")
                if raw_boxes is None:
                    raise ValueError("BoxReferencePrompt mapping must include 'boxes'")
                boxes_per_img = [raw_boxes]
            elif "images" in prompt and "boxes" in prompt:
                ref_images = list(prompt["images"])
                boxes_per_img = list(prompt["boxes"])
            else:
                raise ValueError(
                    "BoxReferencePrompt mapping must include 'image'/'boxes' or 'images'/'boxes'"
                )
        elif (
            isinstance(prompt, Sequence)
            and not isinstance(prompt, (str, bytes, bytearray))
            and len(prompt) == 2
        ):
            imgs, bxs = prompt
            ref_images = (
                list(imgs)
                if isinstance(imgs, Sequence) and not isinstance(imgs, (str, bytes))
                else [imgs]
            )
            boxes_per_img = (
                list(bxs) if ref_images and len(bxs) == len(ref_images) else [bxs]
            )
        else:
            raise TypeError(
                "BoxReferencePrompt expects {'image': ..., 'boxes': ...} or (images, boxes)"
            )

        if not ref_images or len(ref_images) != len(boxes_per_img):
            raise ValueError(
                "BoxReferencePrompt images and boxes must be non-empty and match in length"
            )

        validated_boxes: list[list[list[float]]] = []
        for img, boxes in zip(ref_images, boxes_per_img):
            arr = to_numpy(boxes, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] == 0:
                raise ValueError(
                    "Each visual prompt entry must contain at least one [x1, y1, x2, y2] box"
                )
            if (
                not np.isfinite(arr).all()
                or (arr[:, 2] <= arr[:, 0]).any()
                or (arr[:, 3] <= arr[:, 1]).any()
            ):
                raise ValueError(
                    "BoxReferencePrompt boxes must be finite with x2 > x1 and y2 > y1"
                )
            size = getattr(img, "size", None)
            if isinstance(size, (tuple, list)) and len(size) == 2:
                w, h = float(size[0]), float(size[1])
                if (
                    (arr[:, 0] < 0).any()
                    or (arr[:, 1] < 0).any()
                    or (arr[:, 2] > w).any()
                    or (arr[:, 3] > h).any()
                ):
                    raise ValueError(
                        "BoxReferencePrompt boxes must lie within reference image bounds"
                    )
            validated_boxes.append(arr.tolist())
        return ref_images, validated_boxes


class InstructionPrompt:
    """Normalize free-form VLM instruction text with an explicit per-model default."""

    class_labels = False

    def __init__(self, *, default: str = "Detect all objects.") -> None:
        self.default = default

    def __call__(self, prompt: Any) -> str:
        if prompt is None:
            return self.default
        if not isinstance(prompt, str):
            raise TypeError("InstructionPrompt expects a string or None")
        text = prompt.strip()
        return text if text else self.default


# Outputs


_EMPTY_BOXES = np.empty((0, 4), dtype=np.float64)


_EMPTY_SCORES = np.empty((0,), dtype=np.float64)


_EMPTY_CIDS = np.empty((0,), dtype=np.int32)


def _empty_record(*, scoreless: bool = False) -> dict[str, Any]:
    return {
        "boxes": _EMPTY_BOXES,
        "scores": None if scoreless else _EMPTY_SCORES,
        "labels": [],
        "class_ids": _EMPTY_CIDS,
    }


class BaseOutputHook:
    """Convert native output to detection records and build frames without filtering.

    Native mode preserves the original object. Thresholding, class selection,
    NMS, clipping and output limiting belong to native postprocessors or explicit
    operations on the returned detections.
    """

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
        names: Optional[Mapping[int, Any] | Sequence[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        records = self.format(predictions, names=names, **kwargs)
        return build_detections(images, records, metadata=metadata, names=names)

    def format(self, predictions: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise NotImplementedError


class DenseDetectionOutput(BaseOutputHook):
    """Read standard dense (B, N, 4+C) normalized xyxy boxes and class scores.

    Native models own their detection heads and return this layout directly.
    Use normalized=False only for already decoded pixel-coordinate predictions.
    """

    def __init__(self, *, normalized: bool = True):
        self.normalized = normalized

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        if self.normalized and kwargs.get("image_sizes") is None:
            kwargs["image_sizes"] = [source_size(image) for image in images]
        return super().__call__(images, predictions, **kwargs)

    def format(
        self,
        predictions: Any,
        *,
        image_sizes: Optional[Sequence[tuple[int, int]]] = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        dense = to_numpy(predictions, dtype=np.float64)
        if dense.ndim != 3 or dense.shape[-1] < 5:
            raise ValueError(
                "Dense detections must have shape (batch, candidates, 4 + classes)"
            )
        if image_sizes is not None and len(dense) != len(image_sizes):
            raise ValueError("Dense batch and image_sizes must have equal length")
        scores = dense[..., 4:]
        if not np.isfinite(dense).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError(
                "Dense predictions require finite boxes and class scores in [0, 1]"
            )
        _, candidates, channels = dense.shape
        num_classes = channels - 4
        class_ids = np.tile(np.arange(num_classes), candidates).tolist()
        if self.normalized and image_sizes is None:
            raise ValueError("Normalized dense predictions require image_sizes")
        records = []
        for index, sample in enumerate(dense):
            boxes = sample[:, :4]
            if self.normalized:
                width, height = image_sizes[index]
                boxes = boxes * [width, height, width, height]
            records.append(
                {
                    "boxes": np.repeat(boxes, num_classes, axis=0),
                    "scores": sample[:, 4:].reshape(-1),
                    "labels": class_ids,
                }
            )
        return DetectionOutput().format(records, names=names)


class DetectionOutput(BaseOutputHook):
    """Format standard ``list[dict]`` detections (Torchvision, HF closed-set)."""

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Sequence) or isinstance(
            predictions, (str, bytes)
        ):
            raise TypeError("DetectionOutput expects a sequence of per-image dicts")

        records: list[dict[str, Any]] = []
        for item in predictions:
            if not isinstance(item, Mapping):
                raise TypeError("Each item in DetectionOutput must be a mapping")
            boxes = to_numpy(item.get("boxes", _EMPTY_BOXES), dtype=np.float64)
            scores = to_numpy(item.get("scores", _EMPTY_SCORES), dtype=np.float64)
            raw_labels = list(item.get("labels", ()))
            labels, class_ids = resolve_labels(raw_labels, names=names)
            cids_arr = np.array(
                [cid if cid is not None else -1 for cid in class_ids],
                dtype=np.int32,
            )
            boxes, scores, cids_arr, labels = validate_boxes(
                boxes, scores, cids_arr, labels
            )
            records.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels or [],
                    "class_ids": cids_arr if cids_arr is not None else _EMPTY_CIDS,
                }
            )
        return records


class SuperGradientsDetectionOutput(BaseOutputHook):
    """Convert native SuperGradients image predictions without additional filtering."""

    def format(self, predictions: Any, *, names=None, **kwargs) -> list[dict[str, Any]]:
        if predictions is None:
            return []
        frames = [predictions] if hasattr(predictions, "prediction") else predictions
        records = []
        for frame in frames:
            prediction = frame.prediction
            records.append(
                {
                    "boxes": prediction.bboxes_xyxy,
                    "scores": prediction.confidence,
                    "labels": prediction.labels,
                }
            )
        return DetectionOutput().format(records, names=names)


class SupervisionDetectionOutput(BaseOutputHook):
    """Convert supervision.Detections with native class IDs and optional class names.

    The hook does not import supervision. It accepts a single result or a batch
    of results and preserves class names embedded in the upstream result data.
    A configured background_id is a reserved non-object slot, unless names
    explicitly maps that ID to a foreground class. Native mode is unchanged.
    """

    def format(self, predictions: Any, *, names=None, background_id=None, **kwargs) -> list[dict[str, Any]]:
        if predictions is None:
            return []
        frames = [predictions] if hasattr(predictions, "xyxy") else predictions
        records = []
        for frame in frames:
            boxes = to_numpy(frame.xyxy, dtype=np.float64).reshape(-1, 4)
            scores = (
                None
                if frame.confidence is None
                else to_numpy(frame.confidence, dtype=np.float64)
            )
            raw_ids = frame.class_id
            if raw_ids is None and len(boxes):
                raise ValueError("Detection output requires native class_id values")
            class_ids = to_numpy(raw_ids, dtype=np.int32).reshape(-1)
            native_labels = getattr(frame, "data", {}).get("class_name")
            name_map = {} if names is None else _normalize_names(names)
            labels = [
                name_map.get(
                    int(cid),
                    (
                        str(native_labels[index])
                        if native_labels is not None
                        else str(int(cid))
                    ),
                )
                for index, cid in enumerate(class_ids)
            ]
            boxes, scores, class_ids, labels = validate_boxes(
                boxes, scores, class_ids, labels
            )
            if background_id is not None and background_id not in name_map:
                foreground = class_ids != background_id
                boxes = boxes[foreground]
                scores = None if scores is None else scores[foreground]
                class_ids = class_ids[foreground]
                labels = [label for label, keep in zip(labels, foreground, strict=True) if keep]
            records.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "class_ids": class_ids,
                    "labels": labels,
                }
            )
        return records


class GroundedDetectionOutput(BaseOutputHook):
    """Format open-vocabulary / grounded ``list[dict]`` outputs (Grounding DINO, OWLv2)."""

    def format(
        self,
        predictions: Any,
        *,
        queries: Optional[Sequence[str]] = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Sequence) or isinstance(
            predictions, (str, bytes)
        ):
            raise TypeError(
                "GroundedDetectionOutput expects a sequence of per-image dicts"
            )

        records: list[dict[str, Any]] = []
        for item in predictions:
            if not isinstance(item, Mapping):
                raise TypeError(
                    "Each item in GroundedDetectionOutput must be a mapping"
                )
            boxes = to_numpy(item.get("boxes", _EMPTY_BOXES), dtype=np.float64)
            scores = to_numpy(item.get("scores", _EMPTY_SCORES), dtype=np.float64)
            raw_labels = item.get("text_labels")
            if raw_labels is None:
                raw_labels = item.get("labels", ())

            # Drop empty / whitespace-only labels (common in Grounding DINO)
            raw_list = list(raw_labels)
            keep_idx = [
                i
                for i, lbl in enumerate(raw_list)
                if lbl is not None and (not isinstance(lbl, str) or lbl.strip())
            ]
            if len(keep_idx) != len(raw_list):
                boxes = boxes[keep_idx] if boxes.size else _EMPTY_BOXES
                scores = scores[keep_idx] if scores.size else _EMPTY_SCORES
                raw_list = [raw_list[i] for i in keep_idx]

            labels, class_ids = resolve_labels(raw_list, names=names, queries=queries)
            cids_arr = np.array(
                [cid if cid is not None else idx for idx, cid in enumerate(class_ids)],
                dtype=np.int32,
            )
            boxes, scores, cids_arr, labels = validate_boxes(
                boxes, scores, cids_arr, labels
            )
            records.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels or [],
                    "class_ids": cids_arr if cids_arr is not None else _EMPTY_CIDS,
                }
            )
        return records


class ScorelessDetectionOutput(BaseOutputHook):
    """Format VLM dict outputs that carry boxes and labels without confidence scores."""

    def format(
        self,
        predictions: Any,
        *,
        task: Optional[str] = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        items = [predictions] if isinstance(predictions, Mapping) else list(predictions)
        records: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, Mapping):
                raise TypeError(
                    "Each item in ScorelessDetectionOutput must be a mapping"
                )
            payload = (
                item.get(task, item) if task is not None and task in item else item
            )
            raw_boxes = payload.get("bboxes", payload.get("boxes", _EMPTY_BOXES))
            raw_labels = list(payload.get("labels", ()))
            boxes = to_numpy(raw_boxes, dtype=np.float64)
            labels, class_ids = resolve_labels(raw_labels, names=names)
            cids_arr = np.array(
                [cid if cid is not None else idx for idx, cid in enumerate(class_ids)],
                dtype=np.int32,
            )
            boxes, _, cids_arr, labels = validate_boxes(boxes, None, cids_arr, labels)
            records.append(
                {
                    "boxes": boxes,
                    "scores": None,
                    "labels": labels or [],
                    "class_ids": cids_arr if cids_arr is not None else _EMPTY_CIDS,
                }
            )
        return records


_BOX_PATTERN = re.compile(r"<box>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*</box>")


_NONE_BOX_PATTERN = re.compile(r"<box>\s*None\s*</box>", re.IGNORECASE)


def _locate_response_text(response: Any) -> Any:
    return response[0] if isinstance(response, tuple) else response


def _locate_boxes(answer: Any, width: int, height: int) -> list[list[float]]:
    """Parse and dequantize coordinate tokens from Locate Anything output."""
    validators.validate_type(answer, str, "Locate Anything response")

    box_text = _NONE_BOX_PATTERN.sub("None", answer)
    matches = list(_BOX_PATTERN.finditer(box_text))
    if box_text.count("<box>") != len(matches) or box_text.count("</box>") != len(
        matches
    ):
        raise ValueError("Malformed or truncated Locate Anything box output")
    if not matches and not re.search(r"\bnone\b", answer, re.IGNORECASE):
        raise ValueError(
            "Locate Anything returned neither boxes nor an explicit None result"
        )

    raw_coords = []
    for match in matches:
        x1, y1, x2, y2 = map(int, match.groups())
        if not all(0 <= value <= 1000 for value in (x1, y1, x2, y2)):
            raise ValueError("Locate Anything coordinates must be within [0, 1000]")
        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "Locate Anything coordinates must satisfy x1 < x2 and y1 < y2"
            )
        raw_coords.append([x1, y1, x2, y2])

    if not raw_coords:
        return []
    return dequantize_boxes(
        raw_coords, (width, height), bins=1000, src_format="xyxy"
    ).tolist()


class LocateAnythingDetectionOutput(ScorelessDetectionOutput):
    """Preserve native responses or build scoreless detections from box tokens."""

    def format(self, predictions, *, image_sizes, names, **kwargs):
        records = []
        for (width, height), responses in zip(image_sizes, predictions, strict=True):
            boxes, labels = [], []
            for label, response in zip(names.values(), responses, strict=True):
                found = _locate_boxes(_locate_response_text(response), width, height)
                boxes.extend(found)
                labels.extend([label] * len(found))
            records.append({"boxes": boxes, "labels": labels})
        return super().format(records, names=names, **kwargs)

    def __call__(self, images, predictions, *, native=False, **kwargs):
        results = super().__call__(images, predictions, native=native, **kwargs)
        if not native:
            for frame, answers in zip(results, predictions, strict=True):
                frame.metadata["raw_answers"] = [
                    _locate_response_text(answer) for answer in answers
                ]
                for box in frame:
                    box.metadata.update(score_kind="presence_only", native_score=None)
        return results


class UltralyticsDetectionOutput(BaseOutputHook):
    """Format Ultralytics ``Results`` objects using a single host transfer per frame."""

    def format(self, predictions: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        records: list[dict[str, Any]] = []
        for res in predictions:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                if getattr(res, "obb", None) is not None:
                    raise ValueError(
                        "UltralyticsDetectionOutput only supports 2D axis-aligned boxes, not OBB results"
                    )
                records.append(_empty_record())
                continue
            if not len(boxes):
                records.append(_empty_record())
                continue

            res_names = getattr(res, "names", {}) or {}
            if hasattr(boxes, "data") and boxes.data.shape[-1] >= 6:
                packed = to_numpy(boxes.data[:, :6], dtype=np.float64)
                xyxy = packed[:, :4]
                scores = packed[:, 4]
                cids = packed[:, 5].astype(np.int32, copy=False)
            elif hasattr(boxes, "xyxy"):
                xyxy = to_numpy(boxes.xyxy, dtype=np.float64)
                scores = to_numpy(boxes.conf, dtype=np.float64)
                cids = to_numpy(boxes.cls, dtype=np.int32)
            elif hasattr(boxes, "__iter__"):
                coords_list, scores_list, cids_list = [], [], []
                for box in boxes:
                    raw_xyxy = box.xyxy[0]
                    coords_list.append(
                        raw_xyxy.tolist()
                        if hasattr(raw_xyxy, "tolist")
                        else to_numpy(raw_xyxy, dtype=np.float64)
                    )
                    raw_conf = box.conf[0]
                    scores_list.append(
                        float(
                            raw_conf.item() if hasattr(raw_conf, "item") else raw_conf
                        )
                    )
                    raw_cls = box.cls[0]
                    cids_list.append(
                        int(raw_cls.item() if hasattr(raw_cls, "item") else raw_cls)
                    )
                xyxy = (
                    np.array(coords_list, dtype=np.float64)
                    if coords_list
                    else _EMPTY_BOXES
                )
                scores = (
                    np.array(scores_list, dtype=np.float64)
                    if scores_list
                    else _EMPTY_SCORES
                )
                cids = np.array(cids_list, dtype=np.int32) if cids_list else _EMPTY_CIDS
            else:
                raise TypeError("Unsupported Ultralytics boxes container")

            labels = [res_names.get(int(cid), str(int(cid))) for cid in cids.tolist()]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


def _restore_keras_boxes(
    boxes: np.ndarray, size: tuple[int, int], converter: Any
) -> np.ndarray:
    """Invert integer center crop/pad resize performed by a Keras image converter."""
    if boxes.size == 0 or converter is None:
        return boxes
    target = getattr(converter, "image_size", None)
    if target is None:
        return boxes
    width, height = size
    th, tw = target
    ox = oy = 0.0
    cw, ch = float(width), float(height)
    if getattr(converter, "crop_to_aspect_ratio", False):
        ch = float(max(min(height, int(width * th / tw)), 1))
        cw = float(max(min(width, int(height * tw / th)), 1))
        ox, oy = float((width - int(cw)) // 2), float((height - int(ch)) // 2)
    elif getattr(converter, "pad_to_aspect_ratio", False):
        ch = float(max(height, int(width * th / tw)))
        cw = float(max(width, int(height * tw / th)))
        ox, oy = -float((int(cw) - width) // 2), -float((int(ch) - height) // 2)
    out = boxes.copy()
    out[:, [0, 2]] = out[:, [0, 2]] * (cw / float(tw)) + ox
    out[:, [1, 3]] = out[:, [1, 3]] * (ch / float(th)) + oy
    return out


class KerasDetectionOutput(BaseOutputHook):
    """Format batched KerasCV / KerasHub detection dictionaries."""

    def __init__(self, *, box_format: str = "xyxy", normalized: bool = False) -> None:
        self.box_format = box_format
        self.normalized = normalized

    def format(
        self,
        predictions: Any,
        *,
        image_sizes: Optional[Sequence[tuple[int, int]]] = None,
        image_converter: Any = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        box_format: Optional[str] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Mapping):
            raise TypeError("KerasDetectionOutput expects a batched dictionary")

        fmt = str(
            box_format or predictions.get("_bounding_box_format") or self.box_format
        ).lower()
        b_np = to_numpy(
            predictions.get("boxes", predictions.get("detection_boxes")),
            dtype=np.float64,
        )
        s_np = to_numpy(
            predictions.get(
                "confidence",
                predictions.get("scores", predictions.get("detection_scores")),
            ),
            dtype=np.float64,
        )
        c_raw = predictions.get(
            "classes", predictions.get("labels", predictions.get("detection_classes"))
        )
        c_np = None if c_raw is None else to_numpy(c_raw, dtype=np.int32)
        n_raw = predictions.get("num_detections")
        n_np = None if n_raw is None else to_numpy(n_raw, dtype=np.int64)

        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        batch_size = len(b_np)
        for idx in range(batch_size):
            sample_b = b_np[idx]
            sample_s = s_np[idx]
            sample_c = (
                c_np[idx]
                if c_np is not None
                else np.zeros(len(sample_s), dtype=np.int32)
            )
            limit = min(
                int(n_np[idx]) if n_np is not None else len(sample_s),
                len(sample_b),
                len(sample_s),
                len(sample_c),
            )
            if limit <= 0:
                records.append(_empty_record())
                continue
            valid = (sample_s[:limit] >= 0.0) & (sample_c[:limit] >= 0)
            xyxy = convert_boxes(
                sample_b[:limit][valid], src_format=fmt, dst_format="xyxy"
            )
            if self.normalized and image_sizes is not None:
                xyxy = scale_boxes(xyxy, image_sizes[idx], normalized=True)
            if image_converter is not None and image_sizes is not None:
                xyxy = _restore_keras_boxes(xyxy, image_sizes[idx], image_converter)
            scores = sample_s[:limit][valid]
            cids = sample_c[:limit][valid].astype(np.int32, copy=False)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class TFDetectionOutput(BaseOutputHook):
    """Format TensorFlow Object Detection API batched dictionaries (``yxyx`` norm, 1-indexed)."""

    def __init__(self, *, label_offset: int = -1, normalized: bool = True) -> None:
        self.label_offset = label_offset
        self.normalized = normalized

    def format(
        self,
        predictions: Any,
        *,
        image_sizes: Sequence[tuple[int, int]],
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Mapping):
            raise TypeError("TFDetectionOutput expects a batched dictionary")

        b_np = to_numpy(predictions["detection_boxes"], dtype=np.float64)
        s_np = to_numpy(predictions["detection_scores"], dtype=np.float64)
        c_np = to_numpy(predictions["detection_classes"], dtype=np.int32)
        n_np = to_numpy(predictions["num_detections"], dtype=np.int64)
        if len(b_np) != len(image_sizes):
            raise ValueError(
                "TFDetectionOutput batch size must match image_sizes length"
            )

        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        for idx in range(len(b_np)):
            limit = max(0, int(n_np[idx]))
            if limit == 0:
                records.append(_empty_record())
                continue
            xyxy = convert_boxes(
                b_np[idx, :limit], src_format="yxyx", dst_format="xyxy"
            )
            xyxy = scale_boxes(xyxy, image_sizes[idx], normalized=self.normalized)
            scores = s_np[idx, :limit]
            cids = (c_np[idx, :limit] + self.label_offset).astype(np.int32, copy=False)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class Detectron2Output(BaseOutputHook):
    """Format Detectron2 ``Instances`` (post-processed to original image coordinates)."""

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        items = (
            [predictions]
            if not isinstance(predictions, Sequence)
            else list(predictions)
        )
        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        for inst in items:
            target = (
                inst["instances"]
                if isinstance(inst, Mapping) and "instances" in inst
                else inst
            )
            pred_boxes = getattr(target, "pred_boxes", None)
            if pred_boxes is None:
                records.append(_empty_record())
                continue
            raw_boxes = getattr(pred_boxes, "tensor", pred_boxes)
            xyxy = to_numpy(raw_boxes, dtype=np.float64)
            scores = to_numpy(
                getattr(target, "scores", _EMPTY_SCORES), dtype=np.float64
            )
            cids = to_numpy(
                getattr(target, "pred_classes", _EMPTY_CIDS), dtype=np.int32
            )
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class MMDetectionOutput(BaseOutputHook):
    """Format MMDetection 3.x ``DetDataSample.pred_instances`` outputs."""

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        items = (
            [predictions]
            if not isinstance(predictions, Sequence)
            else list(predictions)
        )
        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        for sample in items:
            inst = getattr(sample, "pred_instances", sample)
            raw_boxes = getattr(inst, "bboxes", None)
            if raw_boxes is None:
                records.append(_empty_record())
                continue
            raw_boxes = getattr(raw_boxes, "tensor", raw_boxes)
            xyxy = to_numpy(raw_boxes, dtype=np.float64)
            scores = to_numpy(getattr(inst, "scores", _EMPTY_SCORES), dtype=np.float64)
            cids = to_numpy(getattr(inst, "labels", _EMPTY_CIDS), dtype=np.int32)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class ConcatenatedDetectionOutput(BaseOutputHook):
    """Format PaddleDetection concatenated ``(bbox[N, 6], bbox_num[B])`` outputs."""

    def __init__(self, *, layout: str = "cls_score_xyxy") -> None:
        if layout not in ("cls_score_xyxy", "xyxy_score_cls"):
            raise ValueError(
                f"Unsupported ConcatenatedDetectionOutput layout: {layout!r}"
            )
        self.layout = layout

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if isinstance(predictions, Mapping):
            bbox_raw = (
                predictions["bbox"] if "bbox" in predictions else predictions["boxes"]
            )
            num_raw = (
                predictions["bbox_num"]
                if "bbox_num" in predictions
                else predictions["boxes_num"]
            )
        elif isinstance(predictions, Sequence) and len(predictions) == 2:
            bbox_raw, num_raw = predictions
        else:
            raise TypeError(
                "ConcatenatedDetectionOutput expects (bbox, bbox_num) or {'bbox': ..., 'bbox_num': ...}"
            )

        bbox_np = to_numpy(bbox_raw, dtype=np.float64)
        counts = to_numpy(num_raw, dtype=np.int64).tolist()
        if any(c < 0 for c in counts):
            raise ValueError("bbox_num counts must be non-negative")
        if sum(counts) != (0 if bbox_np.size == 0 else len(bbox_np)):
            raise ValueError("sum(bbox_num) must equal total rows in bbox")

        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        offset = 0
        for count in counts:
            if count == 0:
                records.append(_empty_record())
                continue
            chunk = bbox_np[offset : offset + count]
            offset += count
            if self.layout == "cls_score_xyxy":
                cids = chunk[:, 0].astype(np.int32, copy=False)
                scores = chunk[:, 1]
                xyxy = chunk[:, 2:6]
            else:
                xyxy = chunk[:, :4]
                scores = chunk[:, 4]
                cids = chunk[:, 5].astype(np.int32, copy=False)
            valid_cid = cids >= 0
            if not valid_cid.all():
                xyxy = xyxy[valid_cid]
                scores = scores[valid_cid]
                cids = cids[valid_cid]
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


__all__ = [
    "ImageBatchTransform",
    "TorchImageBatchTransform",
    "KerasImageBatchTransform",
    "TorchImageInput",
    "DenseDetectionOutput",
    "ProcessorTransform",
    "TorchvisionTransform",
    "Detectron2Transform",
    "MMDetectionTransform",
    "KerasImageTransform",
    "TFDetectionTransform",
    "PaddleDetectionTransform",
    "TorchvisionInput",
    "KerasImageInput",
    "Detectron2Input",
    "MMDetectionInput",
    "TFDetectionInput",
    "PaddleDetectionInput",
    "HuggingFaceTensorInput",
    "ClassPrompt",
    "TextPrompt",
    "LocateAnythingPrompt",
    "GroundingPrompt",
    "TaskPrompt",
    "BoxReferencePrompt",
    "InstructionPrompt",
    "BaseOutputHook",
    "DetectionOutput",
    "SuperGradientsDetectionOutput",
    "SupervisionDetectionOutput",
    "GroundedDetectionOutput",
    "ScorelessDetectionOutput",
    "LocateAnythingDetectionOutput",
    "UltralyticsDetectionOutput",
    "KerasDetectionOutput",
    "TFDetectionOutput",
    "Detectron2Output",
    "MMDetectionOutput",
    "ConcatenatedDetectionOutput",
]
