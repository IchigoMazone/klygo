"""Roboflow RF-DETR detection variants through their native prediction API."""

from collections.abc import Mapping

from typing import Any

try:
    from rfdetr import (
        RFDETRBase,
        RFDETRNano,
        RFDETRSmall,
        RFDETRMedium,
        RFDETRLarge,
    )
except ImportError as exc:
    raise ImportError('RF-DETR requires pip install "klygo[rfdetr]".') from exc

from klygo import utils

from ..base import Detector
from .._checkpoint import checkpoint_metadata, class_names
from .._labels import COCO, COCO_CATEGORY_NAMES
from ..hooks import ClassPrompt, SupervisionDetectionOutput

__all__ = ["RFDETRDetect"]


class RFDETRDetect(Detector):
    """Build a real RF-DETR detection variant and preserve native supervision results.

    Parameters
    ----------
    metadata : dict
        Native model class ID, constructor options, optional custom weights. Post options are passed to the native predict method.
    **kwargs : object
        Additional Detector initialization options.
    """

    native_source = True

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="RF-DETR", **kwargs)
        architectures = {
            "RFDETRBase": RFDETRBase,
            "RFDETRNano": RFDETRNano,
            "RFDETRSmall": RFDETRSmall,
            "RFDETRMedium": RFDETRMedium,
            "RFDETRLarge": RFDETRLarge,
        }
        options = self.metadata["model"]
        saved = checkpoint_metadata(options)

        constructor_options = utils.exclude_keys(
            options, ["weights", "dtype", "device_map", "class_names", "model_config", "checkpoint_metadata"]
        )

        constructor_options.update(saved.get("model_config", {}))
        if options["device"] is None:
            constructor_options.pop("device", None)
        if options["weights"] is not None:
            constructor_options["pretrain_weights"] = options["weights"]

        self.model = architectures[self.model_id](**constructor_options)
        names = saved.get("names", self.model.class_names)
        # Native COCO IDs are sparse even though class_names is an 80-item list.
        if (
            not isinstance(names, Mapping)
            and tuple(names) == COCO
            and self.model.model_config.num_classes > len(names)
        ):
            names = COCO_CATEGORY_NAMES

        self.names = (
            dict(names) if isinstance(names, Mapping) else dict(enumerate(names))
        )
        self._background_id = self.model.model_config.num_classes
        if options["dtype"] is not None:
            self.model = self.model.inference(compile=False, dtype=options["dtype"])

        self.prompt_hook = ClassPrompt()
        self.output_hook = SupervisionDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Call the original RF-DETR predictor, including its processor/postprocessor."""

        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        options = {**self.metadata["post"], **kwargs}

        predictions = self.model.predict(images, **options)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            background_id=self._background_id,
            metadata={"prompt": prompt, **self.metadata["post"]},
        )
