"""KerasHub RetinaNet ResNet50-FPN COCO detector."""

from contextlib import nullcontext
from typing import Any

try:
    import keras
    import keras_hub
except ImportError as exc:
    raise ImportError('RetinaNet requires pip install "klygo[keras-hub]".') from exc

from ._keras_detector import _KerasImageDetector
from .._labels import COCO_CATEGORY_NAMES
from ..hooks import (
    ClassPrompt,
    KerasDetectionOutput,
    KerasImageInput,
    ProcessorTransform,
)

__all__ = ["KerasHubRetinaNetDetect"]


class KerasHubRetinaNetDetect(_KerasImageDetector):
    """Load the real KerasHub RetinaNetObjectDetector COCO preset.

    Parameters
    ----------
    metadata : dict
        Preset ID, optional local preset weights and native device. Model-owned
        preprocessing and box decoding are shared with the D-FINE workflow.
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
            self.model = keras_hub.models.RetinaNetObjectDetector.from_preset(
                options.get("weights") or self.model_id,
                load_weights=options["load_weights"],
                dtype=options["dtype"],
            )
        if engine == "torch":
            self.model.to(options["device"])
        self.names = dict(COCO_CATEGORY_NAMES)

        self.transform_hook = ProcessorTransform(
            processor=self.model.preprocess_samples
        )
        self.input_hook = KerasImageInput()
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = KerasDetectionOutput()
