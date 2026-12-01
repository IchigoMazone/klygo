"""Florence-2 detection using the built-in Transformers implementation."""

from typing import Any

try:
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
except ImportError as exc:
    raise ImportError('Florence-2 requires pip install "klygo[florence2]".') from exc

from ..base import Detector
from ..functional import source_size
from ..hooks import HuggingFaceTensorInput, TaskPrompt, ScorelessDetectionOutput

__all__ = ["Florence2Detect"]


class Florence2Detect(Detector):
    """Generate Florence-2 box tokens; preserve the original generate result natively.

    Managed output supports OD, dense region captions and caption-to-phrase
    grounding, which have boxes and labels but no confidence scores.
    """

    stream_state_isolation = False

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Hugging Face", **kwargs)

        options = dict(self.metadata["model"])
        weights = options.pop("weights")
        device = options.pop("device")
        processor_options = dict(self.metadata["processor"])

        self.processor = AutoProcessor.from_pretrained(
            self.model_id, **processor_options
        )

        self.model = Florence2ForConditionalGeneration.from_pretrained(
            weights or self.model_id, **options
        )

        if options.get("device_map") is None:
            self.model.to(device)

        self.model.eval()
        self.names = {}

        self.input_hook = HuggingFaceTensorInput()
        self.prompt_hook = TaskPrompt()
        self.output_hook = ScorelessDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Generate once; return native output or parse managed box detections."""
        kwargs.pop("verbose", None)

        task, text = self.prompt_hook(prompt)

        if not native and task not in {
            "<OD>",
            "<DENSE_REGION_CAPTION>",
            "<CAPTION_TO_PHRASE_GROUNDING>",
        }:
            raise ValueError("Managed Florence-2 output requires a box-and-label task")

        if task == "<CAPTION_TO_PHRASE_GROUNDING>" and not text:
            raise ValueError("Caption-to-phrase grounding requires prompt text")

        inputs = self.processor(
            images=images,
            text=[task + (text or "")] * len(images),
            return_tensors="pt",
        )

        device, dtype = self.input_hook.model_device_dtype(self.model)
        inputs = self.input_hook(inputs, device=device, dtype=dtype)

        generation = {**self.metadata["generation"], **kwargs}

        with self.input_hook.inference_context(device, dtype):
            predictions = self.model.generate(**inputs, **generation)

        if not native:
            sequences = (
                predictions.sequences
                if hasattr(predictions, "sequences")
                else predictions
            )

            texts = self.processor.batch_decode(sequences, skip_special_tokens=False)

            predictions = [
                self.processor.post_process_generation(
                    text,
                    task=task,
                    image_size=source_size(image),
                )
                for text, image in zip(texts, images, strict=True)
            ]

        return self.output_hook(
            images,
            predictions,
            native=native,
            task=task,
            metadata={"task": task, "confidence_available": False},
        )
