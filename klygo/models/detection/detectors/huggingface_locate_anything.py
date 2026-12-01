"""Optional NVIDIA LocateAnything-3B inference using its single-image API.

The upstream model generates box tokens without confidence scores. Klygo marks
these detections as ``presence_only`` with ``confidence_available=False``.
"""

import math
import re
from typing import Any, Dict, List, Sequence

from PIL import Image

try:
    import torch
    import transformers
except ImportError as error:
    raise ImportError('Install the integration with pip install "klygo[locate-anything]"') from error

from klygo import validators
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import HuggingFaceTensorInput, LocateAnythingPrompt, LocateAnythingDetectionOutput

__all__ = ["LocateAnythingDetect"]

_REVISION = "c32291ca5e996f5a7a485845b4f57a233936bba0"

_ALLOWED_LOADING_OPTIONS = {
    "trust_remote_code",
    "revision",
    "device",
    "torch_dtype",
    "cache_dir",
    "local_files_only",
    "device_map",
    "weights",
}


class LocateAnythingDetect(Detector):
    """Load the pinned NVIDIA model with explicit remote-code consent."""

    def __init__(self, metadata: Any = None, **kwargs: Any) -> None:
        super().__init__(metadata=metadata, backend="Hugging Face", **kwargs)

        options = dict(self.metadata.get("model", {}))
        weights = options.pop("weights", None)
        if options.get("trust_remote_code") is not True:
            raise ValueError(
                "Locate Anything requires explicit model_trust_remote_code=True "
                "to load NVIDIA's custom code"
            )

        unsupported_options = set(options) - _ALLOWED_LOADING_OPTIONS
        if unsupported_options:
            raise ValueError(f"Unsupported Locate Anything loading options: {sorted(unsupported_options)}")

        revision = options.get("revision", _REVISION)
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Locate Anything revision must be a full commit hash")

        if transformers.__version__ != "4.57.1":
            raise ImportError(
                "Locate Anything requires transformers==4.57.1; "
                "use an isolated klygo[locate-anything] environment"
            )

        device = torch.device(options.get("device", "cuda"))
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                "Locate Anything requires CUDA-enabled PyTorch and an NVIDIA GPU; "
                "CPU inference is unsupported by this adapter"
            )

        dtype = options.get("torch_dtype", torch.bfloat16)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.replace("torch.", ""), None)
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("torch_dtype must be float16, bfloat16 or float32")
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU lacks bfloat16 support; select model_torch_dtype='float16'")

        loading_kwargs = {
            "trust_remote_code": True,
            "revision": revision,
            "cache_dir": options.get("cache_dir", "artifacts/weights/locate-anything"),
            "local_files_only": options.get("local_files_only", False),
        }
        model_loading_kwargs = dict(loading_kwargs)
        if options.get("device_map") is not None:
            model_loading_kwargs["device_map"] = options["device_map"]

        config = transformers.AutoConfig.from_pretrained(self.model_id, **loading_kwargs)
        if getattr(config, "model_type", None) != "locateanything":
            raise ValueError("Checkpoint config must have model_type='locateanything'")

        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_id, **loading_kwargs)
        self.processor = transformers.AutoProcessor.from_pretrained(self.model_id, **loading_kwargs)
        for callback_name in ("py_apply_chat_template", "process_vision_info"):
            if not callable(getattr(self.processor, callback_name, None)):
                raise ValueError(f"Unsupported Locate Anything processor: missing {callback_name}")

        self.model = transformers.AutoModel.from_pretrained(
            weights or self.model_id,
            config=config,
            torch_dtype=dtype,
            **model_loading_kwargs,
        )
        if options.get("device_map") is None:
            self.model = self.model.to(device)
        self.model = self.model.eval()
        self._revision = revision
        self.input_hook = HuggingFaceTensorInput()
        self.prompt_hook = LocateAnythingPrompt()
        self.output_hook = LocateAnythingDetectionOutput()

    def forward(
        self,
        images: Sequence[Image.Image],
        prompt: Any = None,
        native: bool = False,
        **kwargs,
    ) -> List[Any]:
        """Generate box tokens for each image/query and normalize coordinates."""
        kwargs.pop("verbose", None)
        prompt_list = self.prompt_hook(prompt)

        self.names = {class_id: label for class_id, label in enumerate(prompt_list)}
        self._active_prompt = list(prompt_list)

        if self.metadata.get("post") or self.metadata.get("processor"):
            raise ValueError("Locate Anything does not expose confidence thresholds or processor overrides")

        generation = {**self.metadata.get("generation", {}), **kwargs}
        unknown_options = set(generation) - {
            "generation_mode", "max_new_tokens", "temperature", "top_p",
            "repetition_penalty", "do_sample",
        }
        if unknown_options:
            raise ValueError(f"Unsupported Locate Anything generation options: {sorted(unknown_options)}")

        if generation["generation_mode"] not in ("fast", "hybrid", "slow"):
            raise ValueError("generation_mode must be fast, hybrid or slow")
        validators.validate_count(generation["max_new_tokens"], "max_new_tokens")
        validators.validate_type(generation["do_sample"], bool, "do_sample")
        for key in ("temperature", "top_p", "repetition_penalty"):
            val = generation[key]
            validators.validate_type(val, (int, float), key)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0 or (key == "top_p" and val > 1):
                raise ValueError(f"Invalid generation option {key}")

        dev, dtype = self.input_hook.model_device_dtype(self.model)

        raw_answers = []
        for image in images:
            image_responses = []
            for label in prompt_list:
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": self.prompt_hook.format(label)},
                    ],
                }]
                templated_text = self.processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                vision_pictures, vision_videos = self.processor.process_vision_info(messages)
                inputs = self.input_hook(
                    self.processor(text=[templated_text], images=vision_pictures, videos=vision_videos, return_tensors="pt"),
                    device=dev,
                    dtype=dtype,
                )
                with self.input_hook.inference_context(dev, dtype):
                    response = self.model.generate(
                        pixel_values=inputs["pixel_values"],
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        image_grid_hws=inputs.get("image_grid_hws"),
                        tokenizer=self.tokenizer,
                        use_cache=True,
                        verbose=False,
                        **generation,
                    )
                image_responses.append(response)
            raw_answers.append(image_responses)

        return self.output_hook(
            images,
            raw_answers,
            native=native,
            names=self.names,
            image_sizes=[image.size for image in images],
            metadata={
                "prompt": prompt_list,
                "revision": self._revision,
                "generation": generation,
            },
        )
