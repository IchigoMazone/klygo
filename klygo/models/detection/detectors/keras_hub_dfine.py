"""KerasHub D-FINE COCO detection with model-owned preprocessing and decoding."""

from typing import Any, Dict

try:
    import keras
    import keras_hub
except ImportError as exc:
    raise ImportError('D-FINE requires pip install "klygo[keras-hub]".') from exc

from klygo.models.detection.detectors._keras_detector import _KerasImageDetector
from klygo.models.detection.hooks import (
    KerasImageInput,
    ProcessorTransform,
    ClassPrompt,
    KerasDetectionOutput,
)

from .._labels import COCO

__all__ = ["DFineDetect"]


class DFineDetect(_KerasImageDetector):
    """Run the KerasHub D-FINE COCO preset and return original-image boxes."""

    def __init__(self, metadata: Dict[str, Any], **kwargs: Any) -> None:
        super().__init__(metadata=metadata, backend="Keras", **kwargs)
        self._keras = keras
        config = dict(self.metadata.get("model", {}))
        device = config.get("device")
        if device is not None and self._keras.backend.backend() != "torch":
            raise ValueError("D-FINE device overrides require the Keras Torch engine")
        self.model = keras_hub.models.DFineObjectDetector.from_preset(
            config.get("weights") or self.model_id
        )
        if device is not None:
            self.model.to(device)
        if self.model.num_classes != 80:
            raise ValueError("D-FINE COCO presets must have exactly 80 classes")

        self.names = dict(enumerate(COCO))
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.transform_hook = ProcessorTransform(processor=self.model.preprocess_samples)
        self.input_hook = KerasImageInput()
        self.output_hook = KerasDetectionOutput()
