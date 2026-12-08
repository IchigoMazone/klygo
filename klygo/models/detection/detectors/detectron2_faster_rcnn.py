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

from ..base import Detector
from .._checkpoint import checkpoint_metadata, class_names
from ..hooks import ClassPrompt, Detectron2Input, Detectron2Output, Detectron2Transform

__all__ = ["Detectron2FasterRCNNDetect"]


class Detectron2FasterRCNNDetect(Detector):
    """Build Detectron2 Faster R-CNN from its real model-zoo config and checkpoint.

    Parameters
    ----------
    metadata : dict
        Model-zoo config ID, checkpoint, device and floating dtype.
        ``weights=None`` uses the matching model-zoo checkpoint.
    **kwargs : object
        Additional Detector initialization options.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Detectron2", **kwargs)

        options = self.metadata["model"]
        saved = checkpoint_metadata(options)
        architecture = saved.get("model_config")
        cfg = get_cfg()

        if options["weights"] is not None and architecture is None:
            raise ValueError("Custom Detectron2 weights require the training config in model_config")

        cfg.merge_from_file(architecture if architecture is not None else model_zoo.get_config_file(self.model_id))

        if options["weights"] is not None:
            self.names = class_names(saved.get("names"))
            cfg.MODEL.ROI_HEADS.NUM_CLASSES = max(self.names) + 1
        cfg.MODEL.DEVICE = str(options["device"] or cfg.MODEL.DEVICE)

        self.model = build_model(cfg)
        DetectionCheckpointer(self.model).load(
            model_zoo.get_checkpoint_url(self.model_id)
            if options["weights"] is None
            else str(options["weights"])
        )

        self.model.to(
            device=options["device"],
            dtype=(
                getattr(torch, options["dtype"].removeprefix("torch."))
                if isinstance(options["dtype"], str)
                else options["dtype"]
            ),
        ).eval()

        if options["weights"] is None:
            self.names = dict(enumerate(MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes))

        augmentation = transforms.ResizeShortestEdge(
            cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST
        )

        self.transform_hook = Detectron2Transform(
            processor=augmentation, input_format=cfg.INPUT.FORMAT
        )

        self.input_hook = Detectron2Input()
        self.prompt_hook = ClassPrompt()
        self.output_hook = Detectron2Output()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run one model call and return native output or managed detection frames."""

        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        records = self.transform_hook(images)
        inputs = self.input_hook(records, model=self.model)

        with torch.inference_mode():
            predictions = self.model(inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata=self.metadata["post"],
        )
