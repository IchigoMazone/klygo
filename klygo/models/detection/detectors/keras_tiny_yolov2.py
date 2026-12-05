"""Tiny YOLOv2 VOC architecture implemented exclusively with keras.layers."""

from contextlib import nullcontext
from typing import Any

import numpy as np

try:
    import keras
    from keras import layers, ops
except ImportError as exc:
    raise ImportError(
        'Tiny YOLOv2 requires pip install "klygo[keras]" and a Keras engine.'
    ) from exc

from ..base import Detector
from .._labels import PASCAL_VOC
from ..hooks import (
    ClassPrompt,
    KerasImageBatchTransform,
    KerasImageInput,
    DenseDetectionOutput,
)

__all__ = ["TinyYOLOV2", "KerasTinyYOLOV2Detect"]


@keras.saving.register_keras_serializable(package="klygo")
class TinyYOLOV2(keras.Model):
    """Explicit nine-convolution VOC model with native dense box decoding."""

    def __init__(self, anchors, **kwargs):
        super().__init__(**kwargs)

        anchors = np.asarray(anchors, dtype=np.float32)
        if (
            anchors.shape != (5, 2)
            or not np.isfinite(anchors).all()
            or (anchors <= 0).any()
        ):
            raise ValueError("Expected five finite positive anchor pairs")

        self.anchor_config = anchors.tolist()
        self.anchors = self.add_weight(
            name="anchors",
            shape=(5, 2),
            initializer=keras.initializers.Constant(anchors),
            trainable=False,
        )

        self.model = keras.Sequential(
            [
                layers.Conv2D(
                    16,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_0",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_0", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.MaxPooling2D(2, strides=2, dtype=self.dtype_policy),
                layers.Conv2D(
                    32,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_1",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_1", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.MaxPooling2D(2, strides=2, dtype=self.dtype_policy),
                layers.Conv2D(
                    64,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_2",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_2", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.MaxPooling2D(2, strides=2, dtype=self.dtype_policy),
                layers.Conv2D(
                    128,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_3",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_3", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.MaxPooling2D(2, strides=2, dtype=self.dtype_policy),
                layers.Conv2D(
                    256,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_4",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_4", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.MaxPooling2D(2, strides=2, dtype=self.dtype_policy),
                layers.Conv2D(
                    512,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_5",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_5", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.MaxPooling2D(
                    2, strides=1, padding="same", dtype=self.dtype_policy
                ),
                layers.Conv2D(
                    1024,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_6",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_6", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.Conv2D(
                    1024,
                    3,
                    padding="same",
                    use_bias=False,
                    name="conv_7",
                    dtype=self.dtype_policy,
                ),
                layers.BatchNormalization(
                    epsilon=1e-5, momentum=0.9, name="bn_7", dtype=self.dtype_policy
                ),
                layers.LeakyReLU(negative_slope=0.1, dtype=self.dtype_policy),
                layers.Conv2D(125, 1, name="region_logits", dtype=self.dtype_policy),
            ],
            name="features",
        )

    def build(self, input_shape):
        self.model.build(input_shape)
        super().build(input_shape)

    def forward(self, inputs, training=None):
        logits = self.model(inputs, training=training)

        batch, height, width, _ = ops.shape(logits)
        x = ops.reshape(logits, (batch, height, width, 5, 25))

        # Grid
        cells = ops.ones_like(x[..., 0, 0])
        grid_x = ops.cumsum(cells, axis=2) - 1
        grid_y = ops.cumsum(cells, axis=1) - 1

        # Box centers
        centers = ops.stack(
            [
                (ops.sigmoid(x[..., 0]) + grid_x[..., None]) / width,
                (ops.sigmoid(x[..., 1]) + grid_y[..., None]) / height,
            ],
            axis=-1,
        )

        # Box sizes
        sizes = ops.exp(ops.clip(x[..., 2:4], -20, 20)) * self.anchors
        sizes = ops.stack(
            [
                sizes[..., 0] / width,
                sizes[..., 1] / height,
            ],
            axis=-1,
        )

        # Bounding boxes (xyxy)
        boxes = ops.concatenate(
            [
                centers - sizes / 2,
                centers + sizes / 2,
            ],
            axis=-1,
        )

        # Class scores
        scores = ops.sigmoid(x[..., 4:5]) * ops.softmax(x[..., 5:], axis=-1)

        return ops.reshape(
            ops.concatenate([boxes, scores], axis=-1),
            (batch, height * width * 5, 24),
        )

    def call(self, inputs, training=None):
        return self.forward(inputs, training=training)

    def get_config(self):
        return {
            **super().get_config(),
            "anchors": self.anchor_config,
        }


class KerasTinyYOLOV2Detect(Detector):
    """Build native Keras Tiny YOLOv2 on TensorFlow, Torch or JAX.

    Optional weights use Keras load_weights format; no pretrained download is
    implied. Native returns dense normalized xyxy boxes and class scores.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)

        options = self.metadata["model"]
        engine = keras.backend.backend()
        if engine not in ("torch", "tensorflow"):
            raise ValueError(
                "Select KERAS_BACKEND=torch or tensorflow before importing Keras"
            )
        size = options["image_size"]

        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 32
            or size % 32
        ):
            raise ValueError("image_size must be a positive multiple of 32")

        scope = (
            keras.device(str(options["device"]).replace("cuda", "gpu", 1))
            if engine == "tensorflow" and options["device"] is not None
            else nullcontext()
        )
        with scope:
            self.model = TinyYOLOV2(
                options["anchors"], name="tiny_yolov2_voc", dtype=options["dtype"]
            )
            self.model.build((None, None, None, 3))

            if options["weights"] is not None:
                self.model.load_weights(options["weights"])
        if engine == "torch":
            self.model.to(options["device"])

        self.names = dict(enumerate(PASCAL_VOC))
        processor = keras.Sequential(
            [
                keras.layers.Resizing(size, size, data_format="channels_last"),
                keras.layers.Rescaling(1.0 / 255),
            ]
        )

        self.transform_hook = KerasImageBatchTransform(processor=processor)
        self.input_hook = KerasImageInput()
        self.original_names = dict(self.names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = DenseDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run the raw keras.Model and convert its output without postprocessing."""
        kwargs.pop("verbose", None)
        self.names, _ = self.prompt_hook.prepare(prompt, names=self.original_names)

        with self.input_hook.inference_context(self.model):
            batch = self.transform_hook(images)
            inputs = self.input_hook(batch)
            predictions = self.model(inputs, training=False, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.original_names,
            metadata=self.metadata["post"],
        )
