"""KerasHub RetinaNet ResNet50-FPN COCO detector."""

from typing import Any

try:
    import keras
    import keras_hub
except ImportError as exc:
    raise ImportError('RetinaNet requires pip install "klygo[keras-hub]".') from exc

from ._keras_detector import _KerasImageDetector
from .._labels import COCO, COCO_CATEGORY_NAMES
from ..hooks import ClassPrompt, KerasDetectionOutput, KerasImageInput, ProcessorTransform

__all__ = ["KerasHubRetinaNetDetect"]


class KerasHubRetinaNetDetect(_KerasImageDetector):
    """Load the real KerasHub RetinaNetObjectDetector COCO preset.

    Parameters
    ----------
    metadata : dict
        Preset ID, optional local preset weights and Torch device. Model-owned
        preprocessing and box decoding are shared with the D-FINE workflow.
    **kwargs : object
        Additional Detector initialization options.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)

        self._keras = keras
        options = dict(self.metadata["model"])
        device = options.get("device")
        if device is not None and keras.backend.backend() != "torch":
            raise ValueError(
                "RetinaNet device overrides require the Keras Torch engine"
            )

        self.model = keras_hub.models.RetinaNetObjectDetector.from_preset(
            options.get("weights") or self.model_id,
            load_weights=options["load_weights"],
        )
        if device is not None:
            self.model.to(device)

        names = options.get("names")
        if names is None:
            if self.model.num_classes == 80:
                names = dict(enumerate(COCO))
            elif self.model.num_classes == 91:
                names = COCO_CATEGORY_NAMES
            else:
                raise ValueError(
                    "Supply model_names for a RetinaNet preset with a custom class layout"
                )

        self.names = {int(cid): label for cid, label in names.items()}
        self.transform_hook = ProcessorTransform(processor=self.model.preprocess_samples)
        self.input_hook = KerasImageInput()
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = KerasDetectionOutput()
