"""KerasHub D-FINE COCO detection with model-owned preprocessing and decoding."""

from contextlib import nullcontext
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

from .._checkpoint import checkpoint_metadata, class_names
from .._labels import COCO

__all__ = ["DFineDetect"]


class DFineDetect(_KerasImageDetector):
    """Run the KerasHub D-FINE COCO preset and return original-image boxes."""

    def __init__(self, metadata: Dict[str, Any], **kwargs: Any) -> None:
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
                self.model = keras_hub.models.DFineObjectDetector.from_preset(
                    options.get("weights") or self.model_id, dtype=options["dtype"]
                )
        if engine == "torch":
            self.model.to(options["device"])
        saved = checkpoint_metadata(options)
        native_names = getattr(self.model, "class_names", None)
        self.names = class_names(native_names or saved.get("names", dict(enumerate(COCO)) if options.get("weights") is None else None))
        self.prompt_hook = ClassPrompt()
        self.transform_hook = ProcessorTransform(
            processor=self.model.preprocess_samples
        )

        self.input_hook = KerasImageInput()
        self.output_hook = KerasDetectionOutput()
