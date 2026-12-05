"""Canonical evaluation copies; native and managed prediction objects stay untouched."""

import math
import numpy as np
from klygo import metrics
from .detection.results import Box, Detection, Detections

_ALIASES = {
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
}


def _label(value):
    text = " ".join(str(value).strip().casefold().split())
    return _ALIASES.get(text, text)


def aligned_frames(predictions, targets):
    if len(predictions) != len(targets):
        raise ValueError("Accuracy requires one prediction frame per target frame")
    scored, truth, scoreless = [], [], False
    for prediction, target in zip(predictions, targets):
        if tuple(prediction.image_size) != tuple(target.image_size):
            raise ValueError(
                "Prediction coordinates must be restored to original image sizes"
            )
        sides = []
        for frame in (prediction, target):
            boxes = []
            no_confidence = frame.metadata.get("confidence_available") is False
            scoreless |= frame is prediction and no_confidence
            for box in frame:
                score = 1.0 if no_confidence or box.score is None else float(box.score)
                scoreless |= frame is prediction and (
                    no_confidence or box.score is None
                )
                coords = np.asarray(box.box, dtype=float).reshape(4)
                if not np.isfinite(coords).all() or not math.isfinite(score):
                    raise ValueError("Accuracy requires finite coordinates and scores")
                boxes.append(Box(coords.tolist(), label=_label(box.label), score=score))
            sides.append(
                Detection(
                    boxes,
                    source_id=target.source_id,
                    frame_index=target.frame_index,
                    image_size=target.image_size,
                )
            )
        scored.append(sides[0])
        truth.append(sides[1])
    return Detections(scored), Detections(truth), scoreless


def accuracy(predictions, targets):
    pred, target, scoreless = aligned_frames(predictions, targets)
    result = metrics.evaluate(pred, target, verbose=False)
    return {
        **result,
        "confidence_policy": (
            "equal_score_1.0_evaluation_copy" if scoreless else "native_scores"
        ),
        "label_policy": "casefold, whitespace normalization and explicit VOC-to-COCO aliases",
        "label_aliases": dict(_ALIASES),
        "evaluation_scope": "all ground-truth classes at configured native thresholds",
        "implementation": "Klygo 101-point AP, IoU .50:.95; not COCO crowd/ignore/maxDet evaluation",
        "prediction_objects": pred.total_objects,
        "target_objects": target.total_objects,
    }
