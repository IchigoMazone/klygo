"""Shared batching and result restoration for Keras image detectors."""

from collections import defaultdict


from ..base import Detector
from ..functional import source_size


class _KerasImageDetector(Detector):
    """Run an existing Keras detector while preserving original image identities."""

    def _prepare_inputs(self, inputs):
        prepared = self.transform_hook(inputs)
        prepared, _, _ = self._keras.utils.unpack_x_y_sample_weight(prepared)
        return prepared, self.model.preprocessor.image_converter

    def _decode_predictions(self, predictions, prepared, *, threshold, iou):
        del threshold, iou
        return self.model.decode_predictions(predictions, prepared)

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run a Keras image detector and delegate output formatting/native passthrough to ``output_hook``."""
        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)
        post = dict(self.metadata.get("post", {}))
        threshold, iou = float(post.get("threshold", 0.25)), float(post.get("iou", 0.5))
        batches = defaultdict(list)
        for index, image in enumerate(images):
            batches[source_size(image)].append((index, image))

        frames = [None] * len(images)
        native_batches = []
        metadata = {"threshold": threshold, "iou": iou, "prompt": prompt}
        decoder = None if native else self.model.prediction_decoder
        if decoder is not None:
            previous = decoder.confidence_threshold, decoder.iou_threshold
        try:
            if decoder is not None:
                decoder.confidence_threshold, decoder.iou_threshold = threshold, iou
            with self.input_hook.inference_context(self.model):
                for size, batch in batches.items():
                    indices, batch_images = zip(*batch)
                    inputs = self.input_hook(batch_images)
                    prepared, converter = self._prepare_inputs(inputs)
                    predictions = self.model(prepared, training=False, **kwargs)
                    if native:
                        native_batches.append(
                            self.output_hook(batch_images, predictions, native=True)
                        )
                        continue
                    decoded = self._decode_predictions(
                        predictions, prepared, threshold=threshold, iou=iou
                    )
                    output = self.output_hook(
                        batch_images,
                        decoded,
                        native=native,
                        names=self.names,
                        metadata=metadata,
                        box_format=(
                            self.model.bounding_box_format
                            if hasattr(self.model, "bounding_box_format")
                            else decoder.bounding_box_format
                        ),
                        image_sizes=[size] * len(batch),
                        image_converter=converter,
                    )
                    for index, image, frame in zip(
                        indices, batch_images, output, strict=True
                    ):
                        # The hook's default indices are local to this batch.
                        if getattr(image, "frame_index", None) is None:
                            frame._frame_index = index
                            frame._identity = (frame.source_id, index)
                        frames[index] = frame
        finally:
            if decoder is not None:
                decoder.confidence_threshold, decoder.iou_threshold = previous

        if native:
            return native_batches[0] if len(native_batches) == 1 else native_batches
        return frames
