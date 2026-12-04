"""KerasCV YOLOv8-M Pascal VOC detector, separate from Ultralytics YOLO."""

from typing import Any

try:
    import keras
    import keras_cv
except ImportError as exc:
    raise ImportError('KerasCV YOLOv8 requires pip install "klygo[keras-cv]".') from exc

from ._keras_detector import _KerasImageDetector
from .._labels import PASCAL_VOC
from ..hooks import (
    ClassPrompt,
    KerasDetectionOutput,
    KerasImageInput,
    KerasImageTransform,
)

__all__ = ["KerasCVYOLOV8Detect"]


class KerasCVYOLOV8Detect(_KerasImageDetector):
    """Load KerasCV's pretrained YOLOV8Detector and resize RGB images to its input.

    Parameters
    ----------
    metadata : dict
        Pascal VOC preset, input image size and optional Torch device. Resize
        uses stretching; the output hook restores original pixel coordinates.
    **kwargs : object
        Additional Detector initialization options.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)
        self._keras = keras
        options = dict(self.metadata["model"])
        device = options.get("device")
        if device is not None and keras.backend.backend() != "torch":
            raise ValueError("KerasCV device overrides require the Keras Torch engine")

        self.model = keras_cv.models.YOLOV8Detector.from_preset(
            options.get("weights") or self.model_id,
            bounding_box_format="xyxy",
            load_weights=options["load_weights"],
        )
        if device is not None:
            self.model.to(device)
        if self.model.num_classes != len(PASCAL_VOC):
            raise ValueError(
                "The KerasCV YOLOv8 Pascal VOC preset must have 20 classes"
            )

        self.names = dict(enumerate(PASCAL_VOC))
        self.input_hook = KerasImageInput()
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = KerasDetectionOutput()

        image_size = options["image_size"]
        processor = keras.Sequential([
            keras.layers.Resizing(*image_size, data_format="channels_last")
        ])

        self.transform_hook = KerasImageTransform(
            image_size=image_size, processor=processor
        )

    def _prepare_inputs(self, inputs):
        """Resize the tensor and pass the same geometry to the output hook."""
        prepared = self.transform_hook(inputs)
        return prepared, self.transform_hook
