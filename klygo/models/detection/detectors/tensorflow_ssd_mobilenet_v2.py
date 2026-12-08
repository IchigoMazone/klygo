"""TensorFlow SSD MobileNet V2 320x320 COCO17 detector."""

from collections import defaultdict
from contextlib import nullcontext

from typing import Any
import tempfile

try:
    import tensorflow as tf
except ImportError as exc:
    raise ImportError(
        'TensorFlow detection requires pip install "tensorflow".'
    ) from exc

from ..base import Detector
from ..._cache import cache_lock
from .._checkpoint import checkpoint_metadata, class_names
from klygo import archive, files
from .._labels import COCO_CATEGORY_NAMES
from ..hooks import (
    ClassPrompt,
    TFDetectionTransform,
    TFDetectionInput,
    TFDetectionOutput,
)
from ..functional import source_size

__all__ = ["TensorFlowSSDMobileNetV2Detect"]


class TensorFlowSSDMobileNetV2Detect(Detector):
    """Load the real pretrained SSD MobileNet V2 SavedModel from TensorFlow's zoo.

    Parameters
    ----------
    metadata : dict
        Model directory, signature name and class-ID-to-label names. The
        signature must accept NHWC uint8 RGB images in [0, 255]. Its preprocessing
        remains inside the exported graph. Native returns the signature dict.
    **kwargs : object
        Additional Detector initialization options.

    Examples
    --------
    A custom float-input signature can use an external tf.keras pipeline::

        processor = tf.keras.Sequential([
            tf.keras.layers.Resizing(320, 320, data_format="channels_last"),
            tf.keras.layers.Rescaling(1.0 / 255),
        ])
        transform = TFDetectionTransform(processor=processor)
        input_hook = TFDetectionInput(
            spec=tf.TensorSpec((None, 320, 320, 3), tf.float32),
            input_name="images",
        )
        # inputs = input_hook(transform(images))

    This example produces normalized float32 images. The built-in SSD signature
    expects uint8 pixels in [0, 255] and already contains resize/normalization,
    so its default transform below preserves the original pixel range.
    """

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="TensorFlow", **kwargs)
        options = self.metadata["model"]
        directory = options.get("weights") or options["directory"]
        custom = directory is not None
        if directory is None:
            cache = files.path(options["cache_dir"])
            files.mkdir(cache)
            target = cache / self.model_id
            directory = target / "saved_model"
            with cache_lock(target):
                if not files.is_file(directory / "saved_model.pb"):
                    filename = options["archive_url"].rsplit("/", 1)[-1]
                    if not files.is_file(cache / filename):
                        files.download(options["archive_url"], cache, verbose=False)
                    with tempfile.TemporaryDirectory(dir=cache) as temporary:
                        archive.extract(cache / filename, temporary, verbose=False)
                        extracted = files.path(temporary) / self.model_id
                        if not files.is_file(
                            extracted / "saved_model" / "saved_model.pb"
                        ):
                            raise ValueError(
                                "Downloaded archive does not contain the expected SSD SavedModel"
                            )
                        try:
                            files.move(extracted, target)
                        except FileExistsError:
                            if not files.is_file(directory / "saved_model.pb"):
                                raise

        scope = (
            nullcontext()
            if options["device"] is None
            else tf.device(str(options["device"]).replace("cuda", "gpu", 1))
        )
        dtype = options["dtype"]
        if dtype not in (None, "float32", tf.float32):
            raise TypeError(f"TensorFlow SavedModel does not support dtype={dtype!r}")
        with scope:
            self.model = tf.saved_model.load(str(directory))
        self.signature = self.model.signatures[options["signature"]]
        positional, keywords = self.signature.structured_input_signature
        if positional or len(keywords) != 1:
            raise ValueError(
                "SavedModel signature must expose exactly one named image TensorSpec"
            )
        name, spec = next(iter(keywords.items()))
        if spec.dtype != tf.uint8 or spec.shape.rank != 4 or spec.shape[-1] != 3:
            raise ValueError("SavedModel signature must accept NHWC uint8 RGB images")
        self.names = class_names(
            checkpoint_metadata({**options, "weights": directory}).get(
                "names", dict(COCO_CATEGORY_NAMES) if not custom else None
            )
        )
        processor = None
        height, width = spec.shape[1:3]
        if height is not None and width is not None:
            processor = tf.keras.Sequential(
                [
                    tf.keras.layers.Resizing(
                        height, width, data_format="channels_last"
                    ),
                    tf.keras.layers.Lambda(tf.keras.ops.round),
                ]
            )

        # Round resized pixels before uint8 packing; the graph owns normalization.
        self.transform_hook = TFDetectionTransform(processor=processor)
        self.input_hook = TFDetectionInput(spec=spec, input_name=name)
        self.prompt_hook = ClassPrompt()
        self.output_hook = TFDetectionOutput(label_offset=options["label_offset"])

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Call the exported signature without altering its native output dictionary."""
        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        scope = (
            nullcontext()
            if self.metadata["model"]["device"] is None
            else tf.device(
                str(self.metadata["model"]["device"]).replace("cuda", "gpu", 1)
            )
        )
        if self.transform_hook.processor is not None or len(images) <= 1:
            with scope:
                inputs = self.input_hook(self.transform_hook(images))
                predictions = self.signature(**inputs, **kwargs)
            return self.output_hook(
                images,
                predictions,
                native=native,
                names=self.names,
                image_sizes=[source_size(image) for image in images],
                metadata=self.metadata["post"],
            )

        batches = defaultdict(list)
        for index, image in enumerate(images):
            batches[source_size(image)].append((index, image))
        frames = [None] * len(images)
        native_batches = []
        with scope:
            for size, batch in batches.items():
                indices, batch_images = zip(*batch)
                inputs = self.input_hook(self.transform_hook(batch_images))
                predictions = self.signature(**inputs, **kwargs)
                if native:
                    native_batches.append(
                        self.output_hook(batch_images, predictions, native=True)
                    )
                    continue
                output = self.output_hook(
                    batch_images,
                    predictions,
                    native=False,
                    names=self.names,
                    image_sizes=[size] * len(batch),
                    metadata=self.metadata["post"],
                )
                for index, image, frame in zip(
                    indices, batch_images, output, strict=True
                ):
                    if getattr(image, "frame_index", None) is None:
                        frame._frame_index = index
                        frame._identity = (frame.source_id, index)
                    frames[index] = frame
        if native:
            return native_batches[0] if len(native_batches) == 1 else native_batches
        return frames
