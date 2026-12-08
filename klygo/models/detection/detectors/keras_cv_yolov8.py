"""KerasCV YOLOv8-M Pascal VOC detector, separate from Ultralytics YOLO."""

from contextlib import nullcontext
from typing import Any

try:
    import keras
    import keras_cv
except ImportError as exc:
    raise ImportError('KerasCV YOLOv8 requires pip install "klygo[keras-cv]".') from exc

from ._keras_detector import _KerasImageDetector
from .._checkpoint import checkpoint_metadata, class_names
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
        Pascal VOC preset, input image size and optional native device. Resize
        uses stretching; the output hook restores original pixel coordinates.
    **kwargs : object
        Additional Detector initialization options.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)

        self._keras = keras
        options = self.metadata["model"]
        engine = keras.backend.backend()

        if engine not in ("torch", "tensorflow"):
            raise ValueError(
                "Select KERAS_BACKEND=torch or tensorflow before importing Keras"
            )

        scope = (
            keras.device(str(options["device"]).replace("cuda", "gpu", 1))
            if engine == "tensorflow" and options["device"] is not None
            else nullcontext()
        )
        with scope:
            if options.get("weights") is not None and str(options["weights"]).endswith(".keras"):
                self.model = keras.saving.load_model(options["weights"], compile=False)
            else:
                self.model = keras_cv.models.YOLOV8Detector.from_preset(
                    options.get("weights") or self.model_id,
                    bounding_box_format="xyxy",
                    load_weights=options["load_weights"],
                    dtype=options["dtype"],
                )

        if engine == "torch":
            self.model.to(options["device"])

        saved = checkpoint_metadata(options)
        native_names = getattr(self.model, "class_names", None)
        self.names = class_names(native_names or saved.get("names", dict(enumerate(PASCAL_VOC)) if options.get("weights") is None else None))
        self.input_hook = KerasImageInput()
        self.prompt_hook = ClassPrompt()
        self.output_hook = KerasDetectionOutput()

        image_size = options["image_size"]
        processor = keras.Sequential(
            [keras.layers.Resizing(*image_size, data_format="channels_last")]
        )

        self.transform_hook = KerasImageTransform(
            image_size=image_size, processor=processor
        )

    def _prepare_inputs(self, inputs):
        """Resize the tensor and pass the same geometry to the output hook."""
        prepared = self.transform_hook(inputs)
        return prepared, self.transform_hook
