"""Ultralytics YOLO detection wrapper."""

from typing import Any, Dict

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise ImportError(
        "YOLO requires the Ultralytics model extra. "
        "Install it using 'pip install \"klygo[ultralytics]\"'."
    ) from exc

from klygo import utils
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import ClassPrompt, UltralyticsDetectionOutput


class YOLODetect(Detector):
    """Run a fixed-vocabulary Ultralytics YOLO detector."""

    input_format = "bgr"
    stream_state_isolation = False
    native_source = True

    def __init__(self, metadata: Dict[str, Any], **kwargs) -> None:
        super().__init__(metadata=metadata, **kwargs)
        weights = self.metadata.get("model", {}).get("weights")
        self.model = YOLO(weights or self.model_id)
        self.names = dict(self.model.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO and delegate output formatting/native passthrough to ``output_hook``."""
        model_config = dict(self.metadata.get("model", {}))
        model_config.pop("weights", None)
        post_config = dict(self.metadata.get("post", {}))

        if self.names != self.model.names:
            self.names = dict(self.model.names)

        configured_classes = model_config.pop("classes", None)
        classes = self.prompt_hook(prompt, names=self.names)
        if classes is None:
            classes = configured_classes

        threshold = float(post_config.get("threshold", 0.25))
        iou = float(post_config.get("iou", 0.7))
        options = {
            **model_config,
            **utils.exclude_keys(post_config, ["threshold", "iou", "conf"]),
            "conf": threshold,
            "iou": iou,
            "verbose": False,
            **kwargs,
        }
        if classes is not None:
            options["classes"] = classes

        predictions = self.model.predict(source=images, **options)
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={"prompt": prompt, "classes": classes, "threshold": threshold, "iou": iou},
        )


__all__ = ["YOLODetect"]
