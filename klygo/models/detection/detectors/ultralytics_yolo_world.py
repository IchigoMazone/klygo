"""Ultralytics YOLO-World detection wrapper."""

from typing import Any, Dict

try:
    import torch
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

        options = self.metadata["model"]
        weights = options.get("weights")

        self.model = YOLOWorld(weights or self.model_id)
        if options["device"] is not None or options["dtype"] is not None:
            self.model.to(
                device=options["device"],
                dtype=(
                    getattr(torch, options["dtype"].removeprefix("torch."))
                    if isinstance(options["dtype"], str)
                    else options["dtype"]
                ),
            )

        self.original_names = dict(self.model.names)
        self.names = dict(self.original_names)
        self.prompt_hook = TextPrompt(allow_none=True)
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO-World and delegate output formatting/native passthrough to ``output_hook``."""
        model_options = self.metadata["model"]
        post_config = dict(self.metadata.get("post", {}))

        self.names, classes = self.prompt_hook.prepare(
            prompt, names=self.original_names
        )
        if list(self.model.names.values()) != classes:
            self.model.set_classes(classes)

        threshold = float(post_config.get("threshold", 0.25))
        iou = float(post_config.get("iou", 0.7))

        options = {
            **utils.exclude_keys(
                model_options, ["weights", "device", "dtype", "device_map", "classes"]
            ),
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
            metadata={
                "prompt": list(self.names.values()),
                "threshold": threshold,
                "iou": iou,
            },
        )


__all__ = ["YOLOWorldDetect"]
