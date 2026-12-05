"""Ultralytics YOLO detection wrapper."""

from typing import Any, Dict

try:
    import torch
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
    native_source = True

    def __init__(self, metadata: Dict[str, Any], **kwargs) -> None:
        super().__init__(metadata=metadata, **kwargs)

        options = self.metadata["model"]
        weights = options.get("weights")
        self.model = YOLO(weights or self.model_id)
        if options["device"] is not None or options["dtype"] is not None:
            self.model.to(
                device=options["device"],
                dtype=(
                    getattr(torch, options["dtype"].removeprefix("torch."))
                    if isinstance(options["dtype"], str)
                    else options["dtype"]
                ),
            )

        self.names = dict(self.model.names)
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO and delegate output formatting/native passthrough to ``output_hook``."""

        model_options = self.metadata["model"]
        post_config = dict(self.metadata.get("post", {}))

        configured_classes = model_options.get("classes")
        self.names, classes = self.prompt_hook.prepare(
            prompt, names=self.original_names
        )
        if classes is None:
            classes = configured_classes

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
        if classes is not None:
            options["classes"] = classes

        predictions = self.model.predict(source=images, **options)
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.original_names,
            metadata={
                "prompt": prompt,
                "classes": classes,
                "threshold": threshold,
                "iou": iou,
            },
        )


__all__ = ["YOLODetect"]
