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
        inferencer = DetInferencer(
            model=self.model_id,
            weights=options["weights"],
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

        self.names = dict(enumerate(self.model.dataset_meta["classes"]))
        pipeline = options.get("pipeline")
        if pipeline is None:
            pipeline = get_test_pipeline_cfg(self.model.cfg)
            pipeline = [dict(step) for step in pipeline]
            if not pipeline or pipeline[0]["type"] not in (
                "LoadImageFromFile",
                "mmdet.LoadImageFromFile",
            ):
                raise ValueError(
                    "Supply model_pipeline for a nonstandard MMDetection test loader"
                )
            pipeline[0]["type"] = "mmdet.LoadImageFromNDArray"

        processor = pipeline if callable(pipeline) else Compose(pipeline)
        self.transform_hook = MMDetectionTransform(processor=processor)
        self.input_hook = MMDetectionInput()
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = MMDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run test_step, including the model-owned data_preprocessor, once."""

        kwargs.pop("verbose", None)
        self.names, _ = self.prompt_hook.prepare(prompt, names=self.original_names)
        records = self.transform_hook(images)
        inputs = self.input_hook(records)

        with torch.inference_mode():
            predictions = self.model.test_step(inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.original_names,
            metadata=self.metadata["post"],
        )
