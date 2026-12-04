"""Detectron2 Faster R-CNN R50-FPN COCO detector."""

from typing import Any

try:
    import torch
    from detectron2 import model_zoo
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import get_cfg
    from detectron2.data import MetadataCatalog, transforms
    from detectron2.modeling import build_model
except ImportError as exc:
    raise ImportError(
        "Detectron2 detection requires PyTorch and Detectron2 installed from its official repository."
    ) from exc

from klygo import files
from ..base import Detector
from ..hooks import ClassPrompt, Detectron2Input, Detectron2Output, Detectron2Transform

__all__ = ["Detectron2FasterRCNNDetect"]


class Detectron2FasterRCNNDetect(Detector):
    """Build Detectron2 Faster R-CNN from its real model-zoo config and checkpoint.

    Parameters
    ----------
    metadata : dict
        Model config, checkpoint, device and optional class names. Config may be
        a local path or model-zoo config name. ``weights=None`` uses zoo weights.
    **kwargs : object
        Additional Detector initialization options.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Detectron2", **kwargs)

        options = dict(self.metadata["model"])
        config = options["config"]
        cfg = get_cfg()
        cfg.merge_from_file(
            str(config) if files.is_file(config) else model_zoo.get_config_file(config)
        )
        cfg.MODEL.DEVICE = options["device"]
        weights = options.get("weights")
        if weights is None:
            weights = (
                cfg.MODEL.WEIGHTS
                if files.is_file(config)
                else model_zoo.get_checkpoint_url(config)
            )
        self.model = build_model(cfg).eval()
        DetectionCheckpointer(self.model).load(weights)
        names = options.get("names")
        if names is None:
            names = (
                MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes
                if cfg.DATASETS.TEST
                else []
            )
        self.names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
        augmentation = transforms.ResizeShortestEdge(
            cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST
        )
        self.transform_hook = Detectron2Transform(
            processor=augmentation, input_format=cfg.INPUT.FORMAT
        )
        self.input_hook = Detectron2Input()
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = Detectron2Output()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run one model call and return native output or managed detection frames."""

        kwargs.pop("verbose", None)
        self.names, _ = self.prompt_hook.prepare(prompt, names=self.original_names)
        records = self.transform_hook(images)
        inputs = self.input_hook(records, model=self.model)

        with torch.inference_mode():
            predictions = self.model(inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.original_names,
            metadata=self.metadata["post"],
        )
