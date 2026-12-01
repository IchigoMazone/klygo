"""Framework-neutral functional primitives for 2D object detection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np


def source_size(source: Any) -> Optional[tuple[int, int]]:
    """Read an image source's size without converting its pixels.

    Parameters
    ----------
    source : object
        A PIL/LazyImage-style source with a ``size`` property, or an array with
        HW/HWC ``shape``. CHW tensors and batched arrays are not supported.

    Returns
    -------
    tuple of int or None
        ``(width, height)``. Array shape takes precedence over ``size`` because
        NumPy's ``size`` is a pixel-element count. Returns None when the source
        exposes neither usable shape nor size metadata.
    """
    shape = getattr(source, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[1]), int(shape[0])
    return getattr(source, "size", None)


def to_numpy(value: Any, *, dtype: Optional[Any] = None) -> np.ndarray:
    """Convert a tensor, array, or sequence to a NumPy array without importing frameworks."""
    if value is None:
        return np.empty((0,), dtype=dtype or np.float64)
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "detach") and callable(value.detach):
        arr = value.detach().cpu().numpy()
    elif hasattr(value, "numpy") and callable(value.numpy):
        arr = value.numpy()
    else:
        arr = np.asarray(value)
    if dtype is not None:
        return arr.astype(dtype, copy=False)
    return arr


def normalize_prompt(
    prompt: Any,
    *,
    allow_none: bool = True,
    allow_empty: bool = False,
) -> Optional[list[str]]:
    """Normalize a string or sequence of strings into a list of stripped labels."""
    if prompt is None:
        if allow_none:
            return None
        raise ValueError("prompt must not be None")

    if isinstance(prompt, str):
        items = [prompt]
    elif isinstance(prompt, Sequence) and not isinstance(prompt, (bytes, bytearray)):
        items = list(prompt)
    else:
        raise TypeError("prompt must be a string or a sequence of strings")

    cleaned: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError("each prompt entry must be a string")
        text = item.strip()
        if not text:
            if not allow_empty:
                raise ValueError("prompt entries must be non-empty strings")
            continue
        cleaned.append(text)

    if not cleaned and not allow_empty:
        raise ValueError("prompt must contain at least one non-empty entry")
    return cleaned


def convert_boxes(
    boxes: Any,
    src_format: str = "xyxy",
    dst_format: str = "xyxy",
) -> np.ndarray:
    """Convert bounding boxes between ``xyxy``, ``yxyx``, ``xywh``, and ``cxcywh``."""
    arr = to_numpy(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")

    src = src_format.lower()
    dst = dst_format.lower()
    if src == dst:
        return arr.copy()

    # Convert source format to canonical xyxy first.
    if src == "xyxy":
        xyxy = arr
    elif src == "yxyx":
        xyxy = arr[:, [1, 0, 3, 2]]
    elif src == "xywh":
        xyxy = np.column_stack(
            [arr[:, 0], arr[:, 1], arr[:, 0] + arr[:, 2], arr[:, 1] + arr[:, 3]]
        )
    elif src == "cxcywh":
        half_w = arr[:, 2] * 0.5
        half_h = arr[:, 3] * 0.5
        xyxy = np.column_stack(
            [
                arr[:, 0] - half_w,
                arr[:, 1] - half_h,
                arr[:, 0] + half_w,
                arr[:, 1] + half_h,
            ]
        )
    else:
        raise ValueError(f"Unsupported source box format: {src_format!r}")

    if dst == "xyxy":
        return xyxy.copy()
    if dst == "yxyx":
        return xyxy[:, [1, 0, 3, 2]].copy()
    if dst == "xywh":
        return np.column_stack(
            [xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]]
        )
    if dst == "cxcywh":
        w = xyxy[:, 2] - xyxy[:, 0]
        h = xyxy[:, 3] - xyxy[:, 1]
        return np.column_stack([xyxy[:, 0] + w * 0.5, xyxy[:, 1] + h * 0.5, w, h])
    raise ValueError(f"Unsupported destination box format: {dst_format!r}")


def _parse_image_size(image_size: tuple[int, int]) -> tuple[int, int]:
    if not isinstance(image_size, (tuple, list)) or len(image_size) != 2:
        raise TypeError("image_size must be a (width, height) pair")
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive")
    return width, height


def scale_boxes(
    boxes: Any,
    image_size: tuple[int, int],
    *,
    normalized: bool = True,
) -> np.ndarray:
    """Scale normalized ``[0, 1]`` boxes to pixel coordinates for ``(width, height)``."""
    arr = to_numpy(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    if not normalized:
        return arr.copy()
    width, height = _parse_image_size(image_size)
    out = arr.copy()
    out[:, [0, 2]] *= width
    out[:, [1, 3]] *= height
    return out


def clip_boxes(boxes: Any, image_size: tuple[int, int]) -> np.ndarray:
    """Clip ``xyxy`` boxes to image bounds ``[0, width] x [0, height]``."""
    arr = to_numpy(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    width, height = _parse_image_size(image_size)
    out = arr.copy()
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(width))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(height))
    return out


def dequantize_boxes(
    boxes: Any,
    image_size: tuple[int, int],
    *,
    bins: int = 1000,
    src_format: str = "xyxy",
) -> np.ndarray:
    """Convert quantized coordinate bins (e.g. ``0..1000``) to pixel ``xyxy`` boxes."""
    if bins <= 0:
        raise ValueError("bins must be a positive integer")
    xyxy = convert_boxes(boxes, src_format=src_format, dst_format="xyxy")
    if xyxy.size == 0:
        return xyxy
    width, height = _parse_image_size(image_size)
    xyxy[:, [0, 2]] *= width / float(bins)
    xyxy[:, [1, 3]] *= height / float(bins)
    return xyxy


def validate_boxes(
    boxes: Any,
    scores: Any = None,
    class_ids: Any = None,
    labels: Optional[Sequence[str]] = None,
    *,
    min_size: float = 0.0,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[list[str]]]:
    """Filter out non-finite or degenerate ``xyxy`` boxes while keeping aligned fields."""
    arr = to_numpy(boxes, dtype=np.float64)
    if arr.size == 0:
        arr = np.empty((0, 4), dtype=np.float64)
    elif arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")

    n = arr.shape[0]
    scores_arr = None if scores is None else to_numpy(scores, dtype=np.float64)
    cids_arr = None if class_ids is None else to_numpy(class_ids, dtype=np.int32)
    labels_list = None if labels is None else [str(lbl) for lbl in labels]

    if n == 0:
        return (
            arr,
            None if scores_arr is None else np.empty((0,), dtype=np.float64),
            None if cids_arr is None else np.empty((0,), dtype=np.int32),
            labels_list,
        )

    valid = (
        np.isfinite(arr).all(axis=1)
        & ((arr[:, 2] - arr[:, 0]) > min_size)
        & ((arr[:, 3] - arr[:, 1]) > min_size)
    )
    if valid.all():
        return arr, scores_arr, cids_arr, labels_list

    return (
        arr[valid],
        None if scores_arr is None else scores_arr[valid],
        None if cids_arr is None else cids_arr[valid],
        (
            None
            if labels_list is None
            else [lbl for lbl, keep in zip(labels_list, valid.tolist()) if keep]
        ),
    )


def filter_scores(
    boxes: Any,
    scores: Any,
    class_ids: Any = None,
    labels: Optional[Sequence[str]] = None,
    *,
    threshold: float = 0.0,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[list[str]]]:
    """Filter detections by confidence threshold; no-op when ``scores is None``."""
    arr = to_numpy(boxes, dtype=np.float64)
    if scores is None:
        return (
            arr if arr.size else np.empty((0, 4), dtype=np.float64),
            None,
            None if class_ids is None else to_numpy(class_ids, dtype=np.int32),
            None if labels is None else [str(lbl) for lbl in labels],
        )

    scores_arr = to_numpy(scores, dtype=np.float64)
    cids_arr = None if class_ids is None else to_numpy(class_ids, dtype=np.int32)
    labels_list = None if labels is None else [str(lbl) for lbl in labels]
    if arr.size == 0:
        return (
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            None if cids_arr is None else np.empty((0,), dtype=np.int32),
            labels_list,
        )

    keep = np.isfinite(scores_arr) & (scores_arr >= float(threshold))
    if keep.all():
        return arr, scores_arr, cids_arr, labels_list
    return (
        arr[keep],
        scores_arr[keep],
        None if cids_arr is None else cids_arr[keep],
        (
            None
            if labels_list is None
            else [lbl for lbl, ok in zip(labels_list, keep.tolist()) if ok]
        ),
    )


def resolve_labels(
    labels: Sequence[Any],
    *,
    names: Optional[Mapping[int, str] | Sequence[str]] = None,
    queries: Optional[Sequence[str]] = None,
) -> tuple[list[str], list[Optional[int]]]:
    """Resolve integer IDs or string labels against ``names`` or dynamic ``queries``."""
    name_map: Optional[dict[int, str]] = None
    rev_map: dict[str, int] = {}
    if names is not None:
        if isinstance(names, Mapping):
            name_map = {int(k): str(v) for k, v in names.items()}
        else:
            name_map = {idx: str(v) for idx, v in enumerate(names)}
        rev_map = {v: k for k, v in name_map.items()}
    elif queries is not None:
        name_map = {idx: str(q) for idx, q in enumerate(queries)}
        rev_map = {v: k for k, v in name_map.items()}

    resolved_labels: list[str] = []
    resolved_ids: list[Optional[int]] = []
    for item in labels:
        if (
            hasattr(item, "item")
            and callable(item.item)
            and not isinstance(item, (str, bytes))
        ):
            item = item.item()
        if not isinstance(item, bool) and isinstance(item, (int, np.integer)):
            cid = int(item)
            resolved_ids.append(cid)
            if name_map is not None and cid in name_map:
                resolved_labels.append(name_map[cid])
            else:
                resolved_labels.append(str(cid))
        else:
            text = str(item).strip()
            resolved_labels.append(text)
            resolved_ids.append(rev_map.get(text))
    return resolved_labels, resolved_ids


__all__ = [
    "source_size",
    "to_numpy",
    "normalize_prompt",
    "convert_boxes",
    "scale_boxes",
    "clip_boxes",
    "dequantize_boxes",
    "validate_boxes",
    "filter_scores",
    "resolve_labels",
]
