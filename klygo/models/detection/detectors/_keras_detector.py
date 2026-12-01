"""Shared batching and result restoration for Keras image detectors."""

from collections import defaultdict
from math import isfinite

from ..base import Detector
from ..functional import source_size


class _KerasImageDetector(Detector):
    """Run an existing Keras detector while preserving original image identities."""

    def _prepare_inputs(self, inputs):
        prepared = self.model.preprocess_samples(inputs)
        prepared, _, _ = self._keras.utils.unpack_x_y_sample_weight(prepared)
        return prepared, self.model.preprocessor.image_converter

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run a Keras image detector and delegate output formatting/native passthrough to ``output_hook``."""
        kwargs.pop("verbose", None)
        allowed_ids = self.prompt_hook(prompt, names=self.names)
        post = dict(self.metadata.get("post", {}))
        threshold, iou = float(post.get("threshold", 0.25)), float(post.get("iou", 0.5))
        if not all(isfinite(value) and 0 <= value <= 1 for value in (threshold, iou)):
            raise ValueError("threshold and iou must be finite values between 0 and 1")

        batches = defaultdict(list)
        for index, image in enumerate(images):
            batches[source_size(image)].append((index, image))

        frames = [None] * len(images)
        native_batches = []
        metadata = {"threshold": threshold, "iou": iou, "prompt": prompt}
        decoder = self.model.prediction_decoder
        previous = decoder.confidence_threshold, decoder.iou_threshold
        try:
            decoder.confidence_threshold, decoder.iou_threshold = threshold, iou
            with self.input_hook.inference_context(self.model):
                for size, batch in batches.items():
                    indices, batch_images = zip(*batch)
                    inputs = self.input_hook(batch_images)
                    prepared, converter = self._prepare_inputs(inputs)
                    predictions = self.model(prepared, training=False, **kwargs)
                    decoded = (
                        predictions
                        if native
                        else self.model.decode_predictions(predictions, prepared)
                    )
                    output = self.output_hook(
                        batch_images,
                        decoded,
                        native=native,
                        names=self.names,
                        metadata=metadata,
                        threshold=threshold,
                        classes=allowed_ids,
                        box_format=(
                            self.model.bounding_box_format
                            if hasattr(self.model, "bounding_box_format")
                            else decoder.bounding_box_format
                        ),
                        image_sizes=[size] * len(batch),
                        image_converter=converter,
                    )
                    if native:
                        native_batches.append(output)
                        continue
                    for index, image, frame in zip(
                        indices, batch_images, output, strict=True
                    ):
                        # The hook's default indices are local to this batch.
                        if getattr(image, "frame_index", None) is None:
                            frame._frame_index = index
                            frame._identity = (frame.source_id, index)
                        frames[index] = frame
        finally:
            decoder.confidence_threshold, decoder.iou_threshold = previous

        if native:
            return native_batches[0] if len(native_batches) == 1 else native_batches
        return frames
