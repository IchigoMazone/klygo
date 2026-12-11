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


