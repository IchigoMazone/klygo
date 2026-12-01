"""Tiny YOLOv2 VOC architecture implemented exclusively with torch.nn."""

from typing import Any

import numpy as np
from PIL import Image

try:
    import torch
    from torch import nn
except ImportError as exc:
    raise ImportError('Tiny YOLOv2 requires pip install "klygo[torch]".') from exc

from ..base import Detector
from .._labels import PASCAL_VOC
from ..hooks import (
    ClassPrompt,
    ImageBatchTransform,
    TorchImageInput,
    DenseDetectionOutput,
)

__all__ = ["TorchTinyYOLOV2Detect"]


class _YOLOV2Region(nn.Module):
    """Differentiable region head with the standard normalized dense output."""

    def __init__(self, anchors):
        super().__init__()
        anchors = torch.as_tensor(anchors, dtype=torch.float32)
        if (
            anchors.shape != (5, 2)
            or not torch.isfinite(anchors).all()
            or (anchors <= 0).any()
        ):
            raise ValueError("Tiny YOLOv2 requires five finite positive anchor pairs")
        self.register_buffer("anchors", anchors)

    def forward(self, logits):
        logits = logits.permute(0, 2, 3, 1)
        batch, height, width, _ = logits.shape
        values = logits.reshape(batch, height, width, 5, 25)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(height, device=logits.device, dtype=logits.dtype),
            torch.arange(width, device=logits.device, dtype=logits.dtype),
            indexing="ij",
        )
        center = torch.stack(
            (
                (values[..., 0].sigmoid() + grid_x[..., None]) / width,
                (values[..., 1].sigmoid() + grid_y[..., None]) / height,
            ),
            dim=-1,
        )
        scale = logits.new_tensor([width, height])
        sizes = values[..., 2:4].clamp(-20, 20).exp() * self.anchors / scale
        boxes = torch.cat((center - sizes / 2, center + sizes / 2), dim=-1)
        scores = values[..., 4:5].sigmoid() * values[..., 5:].softmax(dim=-1)
        return torch.cat((boxes, scores), dim=-1).reshape(batch, height * width * 5, 24)


class _TinyYOLOV2(nn.Module):
    """Nine-convolution VOC network with a differentiable dense region head."""

    def __init__(self, anchors):
        super().__init__()
        self.region = _YOLOV2Region(anchors)
        layers = []
        previous = 3
        for index, channels in enumerate((16, 32, 64, 128, 256, 512, 1024, 1024)):
            layers.extend(
                [
                    nn.Conv2d(previous, channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(channels, eps=1e-5),
                    nn.LeakyReLU(0.1),
                ]
            )
            if index < 5:
                layers.append(nn.MaxPool2d(2, 2))
            elif index == 5:
                # Darknet's stride-one pool pads only the right/bottom edges.
                layers.extend(
                    [nn.ConstantPad2d((0, 1, 0, 1), -float("inf")), nn.MaxPool2d(2, 1)]
                )
            previous = channels
        layers.append(nn.Conv2d(previous, 125, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, images):
        return self.region(self.network(images))


class TorchTinyYOLOV2Detect(Detector):
    """Build native Tiny YOLOv2; optional weights must be this model's state_dict.

    No pretrained download is implied. Without weights, parameters are randomly
    initialized. Native returns dense normalized xyxy boxes and class scores.
    """

    stream_state_isolation = False

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="PyTorch", **kwargs)

        options = self.metadata["model"]
        size = options["image_size"]
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 32
            or size % 32
        ):
            raise ValueError("image_size must be a positive multiple of 32")
        self.model = _TinyYOLOV2(options["anchors"])
        if options["weights"] is not None:
            self.model.load_state_dict(
                torch.load(options["weights"], map_location="cpu", weights_only=True)
            )
        self.model.to(options["device"]).eval()
        self.names = dict(enumerate(PASCAL_VOC))
        processor = (
            lambda image: np.asarray(
                image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32
            )
            / 255
        )
        self.transform_hook = ImageBatchTransform(processor=processor)
        self.input_hook = TorchImageInput()
        self.prompt_hook = ClassPrompt()
        self.output_hook = DenseDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run the raw nn.Module, then delegate managed filtering to the output hook."""
        kwargs.pop("verbose", None)
        classes = self.prompt_hook(prompt, names=self.names)
        batch = self.transform_hook(images)
        inputs = self.input_hook(batch, model=self.model)

        with torch.inference_mode():
            predictions = self.model(inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            classes=classes,
            **self.metadata["post"],
        )
