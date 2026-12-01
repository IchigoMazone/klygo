"""Grounding DINO with explicit configuration, preprocessing, and inference."""

from collections.abc import Mapping
from typing import Any, Dict, List, Union

import PIL.Image

try:
    import torch
    from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor
except ImportError as exc:
    raise ImportError(
        "Grounding DINO requires the Hugging Face model extra. "
        "Install it using 'pip install \"klygo[transformers]\"'."
    ) from exc

from klygo import utils
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import HuggingFaceTensorInput, GroundingPrompt, GroundedDetectionOutput
from klygo.models.detection.results import Detection
from klygo.models.utils import normalize_prompt


class GroundingDinoDetect(Detector):
    """Zero-shot Object Detection — Grounding DINO."""

    def __init__(self, metadata: Dict[str, Any], **kwargs) -> None:
        kwargs.setdefault("backend", "Hugging Face")
        super().__init__(metadata=metadata, **kwargs)
        self._active_prompt = None

        model_config = dict(self.metadata["model"])
        processor_config = dict(self.metadata["processor"])
        weights = model_config.pop("weights", None)

        with self.suppress_warnings():
            self.processor = AutoProcessor.from_pretrained(self.model_id, **processor_config)
            model_architecture = None
            if weights:
                loading_keys = ("cache_dir", "revision", "local_files_only", "trust_remote_code", "token")
                model_architecture = AutoConfig.from_pretrained(
                    self.model_id,
                    **{k: model_config[k] for k in loading_keys if k in model_config},
                )
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                weights or self.model_id,
                config=model_architecture,
                **model_config,
            )
            if "device_map" not in model_config:
                self.model.to("cpu")
            self.model.eval()

        self.prompt_hook = GroundingPrompt()
        self.input_hook = HuggingFaceTensorInput()
        self.output_hook = GroundedDetectionOutput()

    def forward(
        self,
        images: List[PIL.Image.Image],
        prompt: Union[str, List[str]],
        native: bool = False,
        **kwargs,
    ) -> Union[List[Detection], list[dict[str, Any]]]:
        kwargs.pop("verbose", None)
        if not prompt:
            raise ValueError("Grounding DINO requires a non-empty text prompt")

        prompt_list = normalize_prompt(prompt)
        self.names = {class_id: label for class_id, label in enumerate(prompt_list)}
        self._active_prompt = list(prompt_list)

        model_config = dict(self.metadata["model"])
        proc_opts = {**self.metadata["processor"], **kwargs}
        post_opts = {**self.metadata["post"], **kwargs}

        text_str = self.prompt_hook(prompt_list)
        inputs = self.processor(
            images=images,
            text=[text_str] * len(images),
            return_tensors="pt",
            **utils.exclude_keys(proc_opts, ["threshold", "text_threshold"]),
        )
        dev, dtype = self.input_hook.model_device_dtype(self.model)
        inputs = self.input_hook(inputs, device=dev, dtype=dtype)

        loading_keys = [
            "device_map", "torch_dtype", "dtype", "low_cpu_mem_usage", "cache_dir",
            "revision", "local_files_only", "trust_remote_code", "token", "weights",
        ]
        model_options = utils.exclude_keys(model_config, loading_keys)
        with self.input_hook.inference_context(dev, dtype):
            raw = self.model(**inputs, **model_options)
        if native:
            return self.output_hook(images, raw, native=True)

        thresh = float(post_opts.get("threshold", 0.25))
        text_thresh = float(post_opts.get("text_threshold", 0.3))
        target_dev = raw.logits.device if hasattr(raw, "logits") and isinstance(raw.logits, torch.Tensor) else dev
        raw_input_ids = inputs.get("input_ids") if isinstance(inputs, Mapping) else None
        input_ids = self.input_hook.sync(raw_input_ids, target_dev)

        with self.suppress_warnings():
            predictions = self.processor.post_process_grounded_object_detection(
                outputs=raw,
                input_ids=input_ids,
                threshold=thresh,
                text_threshold=text_thresh,
                target_sizes=[img.size[::-1] for img in images],
                **utils.exclude_keys(post_opts, ["threshold", "text_threshold", "target_sizes"]),
            )

        results = self.output_hook(
            images,
            predictions,
            names=self.names,
            metadata={"prompt": prompt_list, "threshold": thresh, "text_threshold": text_thresh},
        )
        if results:
            self.names = dict(results[0]._registry)
        return results


__all__ = ["GroundingDinoDetect"]
