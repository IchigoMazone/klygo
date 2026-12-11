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


from ._hooks_transforms import _normalize_names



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

