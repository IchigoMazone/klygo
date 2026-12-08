"""MMDetection RTMDet Tiny COCO detector and its configured test pipeline."""

from typing import Any

try:
    import torch
    from mmcv.transforms import Compose
    from mmdet.apis import DetInferencer
    from mmdet.utils import get_test_pipeline_cfg
except ImportError as exc:
    raise ImportError(
        "MMDetection requires PyTorch, MMEngine, MMCV and MMDetection 3.x."
    ) from exc

from ..base import Detector
from .._checkpoint import checkpoint_metadata, class_names
from ..hooks import (
    ClassPrompt,
    MMDetectionInput,
    MMDetectionOutput,
    MMDetectionTransform,
)

__all__ = ["MMDetRTMDetDetect"]


class MMDetRTMDetDetect(Detector):
    """Build the real RTMDet model from MMDetection's model zoo and run test_step.

    Parameters
    ----------
    metadata : dict
        Native model ID/config path, checkpoint path, device and
        optional ndarray-compatible test pipeline configuration.
    **kwargs : object
        Additional Detector initialization options.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="MMDetection", **kwargs)

        options = self.metadata["model"]
        saved = checkpoint_metadata(options)
        architecture = saved.get("model_config")
        if architecture is None and str(self.model_id).endswith(".py"):
            architecture = self.model_id
        if options["weights"] is not None and architecture is None:
            raise ValueError("Custom MMDetection weights require the training config in model_config")
        inferencer = DetInferencer(
            model=architecture if architecture is not None else self.model_id,
            weights=None if options["weights"] is None else str(options["weights"]),
            device=options["device"],
            show_progress=False,
        )

        self.model = inferencer.model
        self.model.to(
            device=options["device"],
            dtype=(
                getattr(torch, options["dtype"].removeprefix("torch."))
                if isinstance(options["dtype"], str)
                else options["dtype"]
            ),
        ).eval()

        self.names = class_names(saved.get("names", self.model.dataset_meta.get("classes")))
        pipeline = options.get("pipeline")
        if pipeline is None:
            pipeline = get_test_pipeline_cfg(self.model.cfg)
            pipeline = [dict(step) for step in pipeline]
            if not pipeline or pipeline[0]["type"] not in (
                "LoadImageFromFile",
                "mmdet.LoadImageFromFile",
                "InferencerLoader",
                "mmdet.InferencerLoader",
                "LoadImageFromNDArray",
                "mmdet.LoadImageFromNDArray",
            ):
                raise ValueError(
                    "Supply model_pipeline for a nonstandard MMDetection test loader"
                )
            pipeline[0]["type"] = "mmdet.LoadImageFromNDArray"

        processor = pipeline if callable(pipeline) else Compose(pipeline)
        self.transform_hook = MMDetectionTransform(processor=processor)
        self.input_hook = MMDetectionInput()
        self.prompt_hook = ClassPrompt()
        self.output_hook = MMDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run test_step, including the model-owned data_preprocessor, once."""

        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        records = self.transform_hook(images)
        inputs = self.input_hook(records)

        with torch.inference_mode():
            predictions = self.model.test_step(inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata=self.metadata["post"],
        )
