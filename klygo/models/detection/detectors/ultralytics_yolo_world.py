"""Ultralytics YOLO-World detection wrapper."""

from collections.abc import Iterator
from copy import copy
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
    stream_state_isolation = False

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

        # Store the checkpoint's actual defaults, including custom vocabularies.
        defaults = list(options.get("default_classes", self.model.names.values()))
        self._metadata["model"]["default_classes"] = defaults
        self._settings["model"]["default_classes"] = list(defaults)
        self.prompt_hook = TextPrompt(allow_none=True)
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO-World and delegate output formatting/native passthrough to ``output_hook``."""
        model_options = self.metadata["model"]
        post_config = dict(self.metadata.get("post", {}))

        names, classes = self.prompt_hook.prepare(
            prompt, names=dict(enumerate(model_options["default_classes"]))
        )

        if not classes:
            raise ValueError(
                "YOLO-World checkpoint has no default vocabulary; provide a prompt"
            )

        threshold = float(post_config.get("threshold", 0.25))
        iou = float(post_config.get("iou", 0.7))

        options = {
            **utils.exclude_keys(
                model_options,
                [
                    "weights",
                    "device",
                    "dtype",
                    "device_map",
                    "classes",
                    "default_classes",
                ],
            ),
            **utils.exclude_keys(post_config, ["threshold", "iou", "conf"]),
            "conf": threshold,
            "iou": iou,
            "verbose": False,
            **kwargs,
        }

        with self._prediction_lock:
            backend = self.model
            if native and options.get("stream") and hasattr(backend, "predictor"):
                # Ultralytics holds a predictor lock across yields; give lazy calls
                # a private predictor facade while sharing the native weights.
                backend = copy(backend)
                backend.predictor = None

            def apply_classes():
                if list(backend.names.values()) != classes:
                    backend.set_classes(classes)

            apply_classes()
            predictions = backend.predict(source=images, **options)
            if native and isinstance(predictions, Iterator):

                def generate():
                    try:
                        while True:
                            with self._prediction_lock:
                                apply_classes()
                                try:
                                    result = next(predictions)
                                except StopIteration:
                                    return
                            yield result
                    finally:
                        with self._prediction_lock:
                            predictions.close()

                return generate()
            return self.output_hook(
                images,
                predictions,
                native=native,
                names=names,
                metadata={
                    "prompt": list(names.values()),
                    "threshold": threshold,
                    "iou": iou,
                },
            )


__all__ = ["YOLOWorldDetect"]
