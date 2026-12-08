"""Torchvision Faster R-CNN object detection."""

from os import PathLike

from typing import Any, Dict

try:
    import torch
    from torchvision.transforms import Compose, ToTensor
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
        fasterrcnn_mobilenet_v3_large_fpn,
        fasterrcnn_resnet50_fpn_v2,
    )
except (ImportError, RuntimeError) as exc:
    raise ImportError(
        "Faster R-CNN requires the Torchvision model extra. "
        "Install it using 'pip install \"klygo[torchvision]\"'."
    ) from exc

from klygo import files
from klygo.models.detection.base import Detector
from klygo.models.detection._checkpoint import checkpoint_metadata, class_names
from klygo.models.detection.hooks import (
    TorchvisionInput,
    TorchvisionTransform,
    ClassPrompt,
    DetectionOutput,
)

__all__ = ["FasterRCNNDetect"]


class FasterRCNNDetect(Detector):
    """Run Torchvision Faster R-CNN MobileNetV3-Large FPN."""

    def __init__(self, metadata: Dict[str, Any], **kwargs: Any) -> None:
        super().__init__(metadata=metadata, backend="Torchvision", **kwargs)
        options = self.metadata["model"]
        weights_source = options.get("weights", "DEFAULT")

        variants = {
            "fasterrcnn_mobilenet_v3_large_fpn": (
                fasterrcnn_mobilenet_v3_large_fpn,
                FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            ),
            "fasterrcnn_mobilenet_v3_large_320_fpn": (
                fasterrcnn_mobilenet_v3_large_320_fpn,
                FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            ),
            "fasterrcnn_resnet50_fpn_v2": (
                fasterrcnn_resnet50_fpn_v2,
                FasterRCNN_ResNet50_FPN_V2_Weights,
            ),
        }
        builder, weights_enum = variants.get(
            self.model_id,
            (
                fasterrcnn_mobilenet_v3_large_fpn,
                FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            ),
        )

        constructor_options: Dict[str, Any] = {}
        local_weights = isinstance(weights_source, (str, PathLike)) and files.is_file(
            weights_source
        )
        if weights_source is None or local_weights:
            constructor_options.update(weights=None, weights_backbone=None)
        else:
            constructor_options["weights"] = weights_enum.verify(weights_source)

        categories = weights_enum.DEFAULT.meta["categories"]
        names = {
            cid: name for cid, name in enumerate(categories) if name not in ("__background__", "N/A")
        }

        checkpoint = None
        saved = checkpoint_metadata(options)
        if local_weights:
            checkpoint = torch.load(weights_source, map_location="cpu", weights_only=True)
            saved = checkpoint_metadata(options, checkpoint)
            names = class_names(saved.get("names"))
            state_dict = checkpoint.get("state_dict", checkpoint)
            constructor_options["num_classes"] = state_dict["roi_heads.box_predictor.cls_score.weight"].shape[0]

        constructor_options.update(saved.get("model_config", {}))
        if saved.get("names") is not None:
            names = class_names(saved["names"])
            if weights_source is None:
                constructor_options["num_classes"] = max(names) + 1

        if saved.get("names") is not None:
            if 0 in names and names[0].lower() not in {"__background__", "background", "bg", "n/a"}:
                raise ValueError("Faster R-CNN reserves class ID 0 for background; foreground names start at 1")
            if max(names) + 1 != constructor_options.get("num_classes", max(names)+1):
                raise ValueError("Checkpoint class IDs and Faster R-CNN head size disagree")

        self.model = builder(**constructor_options)
        if checkpoint is not None:
            self.model.load_state_dict(state_dict)

        self.model.to(
            device=options["device"],
            dtype=(
                getattr(torch, options["dtype"].removeprefix("torch."))
                if isinstance(options["dtype"], str)
                else options["dtype"]
            ),
        ).eval()

        self.names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
        self.prompt_hook = ClassPrompt()
        processor = Compose([ToTensor()])

        self.transform_hook = TorchvisionTransform(processor=processor)
        self.input_hook = TorchvisionInput()
        self.output_hook = DetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run Faster R-CNN and delegate output formatting/native passthrough to ``output_hook``."""
        kwargs.pop("verbose", None)
        post_config = dict(self.metadata.get("post", {}))
        self.prompt_hook(prompt, names=self.names)

        transformed = self.transform_hook(images)
        tensors = self.input_hook(transformed, model=self.model)

        with torch.inference_mode():
            predictions = self.model(tensors, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={"prompt": prompt, **post_config},
        )
