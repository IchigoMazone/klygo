"""SuperGradients YOLO-NAS COCO detection using its native prediction pipeline."""

from typing import Any

try:
    import torch
    from super_gradients.training import models as sg_models
except ImportError as exc:
    raise ImportError(
        "YOLO-NAS requires SuperGradients 3.7.1; see docs/models/execution/additional-backends.md for dependency constraints."
    ) from exc

from klygo import utils

from ..base import Detector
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
        self.model = sg_models.get(
            self.model_id,
            checkpoint_path=options["weights"],
            pretrained_weights=(
                None
                if options["weights"] is not None
                else options["pretrained_weights"]
            ),
            **utils.exclude_keys(
                options,
                [
                    "weights",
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
        if options.get("processing") is not None:
            self.model.set_dataset_processing_params(**options["processing"])

        names = self.model._class_names
        if names is None:
            raise ValueError("SuperGradients model must expose native class names")

        self.original_names = (
            dict(names) if isinstance(names, dict) else dict(enumerate(names))
        )
        self.names = dict(self.original_names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = SuperGradientsDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Return native ImagesDetectionPrediction or converted Detection frames."""

        kwargs.pop("verbose", None)
        self.names, _ = self.prompt_hook.prepare(prompt, names=self.original_names)
        post = dict(self.metadata["post"])
        threshold = post.pop("threshold", 0.25)
        options = {**post, "conf": threshold, **kwargs}

        predictions = self.model.predict(images, **options)
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.original_names,
            metadata={"prompt": prompt, **self.metadata["post"]},
        )
