"""TensorFlow SSD MobileNet V2 320x320 COCO17 detector."""

from typing import Any
import tempfile

try:
    import tensorflow as tf
except ImportError as exc:
    raise ImportError(
        'TensorFlow detection requires pip install "tensorflow".'
    ) from exc

from ..base import Detector
from klygo import archive, files
from .._labels import COCO_CATEGORY_NAMES
from ..hooks import ClassPrompt, TFDetectionInput, TFDetectionOutput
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
    """

    stream_state_isolation = False

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="TensorFlow", **kwargs)
        options = dict(self.metadata["model"])
        directory = options["directory"]
        if directory is None:
            cache = files.path(options["cache_dir"])
            files.mkdir(cache)
            target = cache / self.model_id
            directory = target / "saved_model"
            if not files.is_file(directory / "saved_model.pb"):
                filename = options["archive_url"].rsplit("/", 1)[-1]
                if not files.is_file(cache / filename):
                    files.download(options["archive_url"], cache, verbose=False)
                with tempfile.TemporaryDirectory(dir=cache) as temporary:
                    archive.extract(cache / filename, temporary, verbose=False)
                    extracted = files.path(temporary) / self.model_id
                    if not files.is_file(extracted / "saved_model" / "saved_model.pb"):
                        raise ValueError(
                            "Downloaded archive does not contain the expected SSD SavedModel"
                        )
                    try:
                        files.move(extracted, target)
                    except FileExistsError:
                        if not files.is_file(directory / "saved_model.pb"):
                            raise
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
        names = (
            options["names"] if options["names"] is not None else COCO_CATEGORY_NAMES
        )
        self.names = {int(cid): str(label) for cid, label in names.items()}
        self.input_hook = TFDetectionInput(spec=spec, input_name=name)
        self.prompt_hook = ClassPrompt()
        self.output_hook = TFDetectionOutput(label_offset=options["label_offset"])

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Call the exported signature without altering its native output dictionary."""
        kwargs.pop("verbose", None)
        classes = self.prompt_hook(prompt, names=self.names)
        inputs = self.input_hook(images)
        predictions = self.signature(**inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            image_sizes=[source_size(image) for image in images],
            classes=classes,
            **self.metadata["post"],
        )
