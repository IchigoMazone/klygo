"""Tiny YOLOv2 VOC architecture implemented exclusively with keras.layers."""

from typing import Any

import numpy as np
from PIL import Image

try:
    import keras
except ImportError as exc:
    raise ImportError(
        'Tiny YOLOv2 requires pip install "klygo[keras]" and a Keras engine.'
    ) from exc

from ..base import Detector
from .._labels import PASCAL_VOC
from ..hooks import (
    ClassPrompt,
    ImageBatchTransform,
    KerasImageInput,
    DenseDetectionOutput,
)

__all__ = ["KerasTinyYOLOV2Detect"]


@keras.saving.register_keras_serializable(package="klygo")
class _YOLOV2Region(keras.layers.Layer):
    """Native Keras region head returning normalized xyxy and class scores."""

    def __init__(self, anchors, **kwargs):
        super().__init__(**kwargs)
        anchors = np.asarray(anchors, dtype=np.float32)
        if (
            anchors.shape != (5, 2)
            or not np.isfinite(anchors).all()
            or (anchors <= 0).any()
        ):
            raise ValueError("Tiny YOLOv2 requires five finite positive anchor pairs")
        self.anchor_config = anchors.tolist()
        self.anchors = self.add_weight(
            name="anchors",
            shape=(5, 2),
            initializer=keras.initializers.Constant(anchors),
            trainable=False,
        )

    def call(self, logits):
        ops = keras.ops
        batch, height, width, _ = ops.shape(logits)
        values = ops.reshape(logits, (batch, height, width, 5, 25))
        # Derive grids from the input tensor so all constants stay on its device.
        cells = ops.ones_like(values[..., 0, 0])
        grid_y = ops.cumsum(cells, axis=1) - 1
        grid_x = ops.cumsum(cells, axis=2) - 1
        center = ops.stack(
            (
                (ops.sigmoid(values[..., 0]) + grid_x[..., None]) / width,
                (ops.sigmoid(values[..., 1]) + grid_y[..., None]) / height,
            ),
            axis=-1,
        )
        sizes = ops.exp(ops.clip(values[..., 2:4], -20, 20)) * self.anchors
        sizes = ops.stack((sizes[..., 0] / width, sizes[..., 1] / height), axis=-1)
        boxes = ops.concatenate((center - sizes / 2, center + sizes / 2), axis=-1)
        scores = ops.sigmoid(values[..., 4:5]) * ops.softmax(values[..., 5:], axis=-1)
        return ops.reshape(
            ops.concatenate((boxes, scores), axis=-1), (batch, height * width * 5, 24)
        )

    def compute_output_shape(self, input_shape):
        batch, height, width, _ = input_shape
        candidates = None if height is None or width is None else height * width * 5
        return (batch, candidates, 24)

    def get_config(self):
        return {**super().get_config(), "anchors": self.anchor_config}


def _build_tiny_yolov2(anchors):
    inputs = keras.Input(shape=(None, None, 3))
    value = inputs
    for index, channels in enumerate((16, 32, 64, 128, 256, 512, 1024, 1024)):
        value = keras.layers.Conv2D(
            channels, 3, padding="same", use_bias=False, name=f"conv_{index}"
        )(value)
        value = keras.layers.BatchNormalization(
            epsilon=1e-5, momentum=0.9, name=f"bn_{index}"
        )(value)
        value = keras.layers.LeakyReLU(negative_slope=0.1)(value)
        if index < 5:
            value = keras.layers.MaxPooling2D(2, strides=2)(value)
        elif index == 5:
            value = keras.layers.MaxPooling2D(2, strides=1, padding="same")(value)
    output = keras.layers.Conv2D(125, 1, name="region_logits")(value)
    output = _YOLOV2Region(anchors=anchors, name="region")(output)
    return keras.Model(inputs, output, name="tiny_yolov2_voc")


class KerasTinyYOLOV2Detect(Detector):
    """Build native Keras Tiny YOLOv2 on TensorFlow, Torch or JAX.

    Optional weights use Keras load_weights format; no pretrained download is
    implied. Native returns dense normalized xyxy boxes and class scores.
    """

    stream_state_isolation = False

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)

        options = self.metadata["model"]
        size = options["image_size"]
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 32
            or size % 32
        ):
            raise ValueError("image_size must be a positive multiple of 32")
        device = options["device"]
        if device is not None and keras.backend.backend() != "torch":
            raise ValueError("device overrides require the Keras Torch engine")
        self.model = _build_tiny_yolov2(options["anchors"])
        if options["weights"] is not None:
            self.model.load_weights(options["weights"])
        if device is not None:
            self.model.to(device)
        self.names = dict(enumerate(PASCAL_VOC))
        processor = (
            lambda image: np.asarray(
                image.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32
            )
            / 255
        )
        self.transform_hook = ImageBatchTransform(processor=processor)
        self.input_hook = KerasImageInput()
        self.prompt_hook = ClassPrompt()
        self.output_hook = DenseDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run the raw keras.Model and filter only through the managed output hook."""
        kwargs.pop("verbose", None)
        classes = self.prompt_hook(prompt, names=self.names)
        batch = self.transform_hook(images)

        with self.input_hook.inference_context(self.model):
            inputs = self.input_hook(batch)
            predictions = self.model(inputs, training=False, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            classes=classes,
            **self.metadata["post"],
        )
