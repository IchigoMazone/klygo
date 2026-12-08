"""Hugging Face DETR closed-vocabulary object detection."""

from typing import Any, Dict

try:
    from transformers import AutoImageProcessor, AutoModelForObjectDetection
except ImportError as exc:
    raise ImportError(
        "DETR requires the Hugging Face model extra. "
        "Install it using 'pip install \"klygo[transformers]\"'."
    ) from exc

from klygo import utils
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import (
    ClassPrompt,
    DetectionOutput,
    HuggingFaceTensorInput,
)


class DETRDetect(Detector):
    """Load DETR with a fixed checkpoint vocabulary and native HF processors.

    Parameters
    ----------
    metadata : dict
        Registered model, processor and postprocessing configuration.
    **kwargs : Any
        Additional Detector initialization options.
    """

    _supports_device_map = True

    def __init__(self, metadata: Dict[str, Any], **kwargs: Any) -> None:
        super().__init__(metadata=metadata, backend="Hugging Face", **kwargs)
        options = self.metadata["model"]

        weights = options["weights"] or self.model_id

        self.processor = AutoImageProcessor.from_pretrained(
            weights,
            **self.metadata["processor"],
        )

        self.model = AutoModelForObjectDetection.from_pretrained(
            weights,
            **utils.exclude_keys(options, ["weights", "device"]),
        )
        if options["device_map"] is None:
            self.model.to(options["device"])
        self.model.eval()

        self.names = {int(cid): name for cid, name in self.model.config.id2label.items()}
        self.prompt_hook = ClassPrompt()
        self.input_hook = HuggingFaceTensorInput()
        self.output_hook = DetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Return upstream outputs or convert native postprocessed detections."""
        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        post = {**self.metadata["post"], **kwargs}

        inputs = self.processor(
            images=images,
            return_tensors="pt",
            **self.metadata["processor"]
        )

        device, dtype = self.input_hook.model_device_dtype(self.model)
        inputs = self.input_hook(inputs, device=device, dtype=dtype)

        with self.input_hook.inference_context(device, dtype):
            raw = self.model(**inputs)

        predictions = self.processor.post_process_object_detection(
            raw,
            target_sizes=[image.size[::-1] for image in images],
            **post,
        )

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={"prompt": prompt, **post},
        )


__all__ = ["DETRDetect"]
