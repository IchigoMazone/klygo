"""SuperGradients YOLO-NAS COCO detection using its native prediction pipeline."""

from typing import Any
import warnings

try:
    import torch
    from super_gradients.training import models as sg_models
except ImportError as exc:
    raise ImportError(
        "YOLO-NAS requires SuperGradients 3.7.1; see docs/models/execution/additional-backends.md for dependency constraints."
    ) from exc

from klygo import utils

from ..base import Detector
from .._checkpoint import checkpoint_metadata, class_names
from .._labels import COCO
from ..hooks import ClassPrompt, SuperGradientsDetectionOutput

__all__ = ["SuperGradientsYOLONASDetect"]


class SuperGradientsYOLONASDetect(Detector):
    """Load a real YOLO-NAS variant and retain SuperGradients-owned preprocessing.

    Parameters
    ----------
    metadata : dict
        Architecture ID, checkpoint/pretrained dataset, device and optional native
        dataset processing parameters. Native prediction options live
        in the post group; threshold maps to SuperGradients' conf argument.
    **kwargs : object
        Additional Detector initialization options.
    """

    native_source = True

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="SuperGradients", **kwargs)
        options = self.metadata["model"]
        saved = checkpoint_metadata(options)
        options = {**options, **saved.get("model_config", {})}
        if saved.get("names") is not None and options.get("num_classes") is None:
            options["num_classes"] = max(class_names(saved["names"])) + 1
        random_init = options["weights"] is None and options["pretrained_weights"] is None
        if random_init and options.get("num_classes") is None:
            options["num_classes"] = len(COCO)
            warnings.warn(
                f"Initializing '{self.model_id}' with random weights (pretrained_weights=None).",
                UserWarning,
                stacklevel=2,
            )
        self.model = sg_models.get(
            self.model_id,
            checkpoint_path=None if options["weights"] is None else str(options["weights"]),
            pretrained_weights=(
                None
                if options["weights"] is not None
                else options["pretrained_weights"]
            ),
            **utils.exclude_keys(
                options,
                [
                    "weights",
                    "model_config",
                    "class_names",
                    "checkpoint_metadata",
                    "processing",
                    "device",
                    "dtype",
                    "device_map",
                    "pretrained_weights",
                ],
            ),
        )
        self.model.to(
            device=options["device"],
            dtype=(
                getattr(torch, options["dtype"].removeprefix("torch."))
                if isinstance(options["dtype"], str)
                else options["dtype"]
            ),
        ).eval()
        processing = options.get("processing") or saved.get("preprocessing")
        if processing is None and random_init:
            from super_gradients.training.processing.processing import default_yolo_nas_coco_processing_params

            processing = default_yolo_nas_coco_processing_params()
        if processing is not None:
            self.model.set_dataset_processing_params(**processing)

        names = self.model._class_names or saved.get("names")
        if names is None and random_init:
            names = list(COCO)
        if names is None:
            raise ValueError("SuperGradients model must expose native class names")

        self.names = (
            dict(names) if isinstance(names, dict) else dict(enumerate(names))
        )
        self.prompt_hook = ClassPrompt()
        self.output_hook = SuperGradientsDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Return native ImagesDetectionPrediction or converted Detection frames."""

        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        post = dict(self.metadata["post"])
        threshold = post.pop("threshold", 0.25)
        options = {**post, "conf": threshold, **kwargs}

        predictions = self.model.predict(images, **options)
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={"prompt": prompt, **self.metadata["post"]},
        )
