"""Ultralytics YOLO-World detection wrapper."""

from typing import Any, Dict

try:
    from ultralytics import YOLOWorld
except ImportError as exc:
    raise ImportError(
        "YOLO-World requires the Ultralytics model extra. "
        "Install it using 'pip install \"klygo[ultralytics]\"'."
    ) from exc

from klygo import utils
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import TextPrompt, UltralyticsDetectionOutput


class YOLOWorldDetect(Detector):
    """Run an Ultralytics YOLO-World model with prompt-defined classes."""

    input_format = "bgr"
    native_source = True

    def __init__(self, metadata: Dict[str, Any], **kwargs) -> None:
        super().__init__(metadata=metadata, **kwargs)
        weights = self.metadata.get("model", {}).get("weights")
        self.model = YOLOWorld(weights or self.model_id)
        self.original_names = dict(self.model.names)
        self.names = dict(self.original_names)
        self.prompt_hook = TextPrompt(allow_none=True)
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO-World and delegate output formatting/native passthrough to ``output_hook``."""
        model_config = dict(self.metadata.get("model", {}))
        model_config.pop("weights", None)
        post_config = dict(self.metadata.get("post", {}))

        queries = self.prompt_hook(prompt)
        classes = list(self.original_names.values()) if queries is None else queries
        if list(self.model.names.values()) != classes:
            self.model.set_classes(classes)
        self.names = dict(self.model.names)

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

        predictions = self.model.predict(source=images, **options)
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={"prompt": list(self.names.values()), "threshold": threshold, "iou": iou},
        )


__all__ = ["YOLOWorldDetect"]
