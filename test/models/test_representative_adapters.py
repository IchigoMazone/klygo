"""Direct-call contract coverage for all registered detector families."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from klygo.models._benchmark_adapters import ADAPTERS, NativeAdapter
from klygo.models._benchmark_timing import StageTiming
from klygo.models.detection.results import build_detections
from klygo.models.load import _get_registry


class Native(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.names = {0: "cat", 1: "dog"}
        self.prediction_decoder = SimpleNamespace(
            confidence_threshold=0.1, iou_threshold=0.9, bounding_box_format="xyxy"
        )
        self.bounding_box_format = "xyxy"
        self.calls = []

    def forward(self, inputs=None, **kwargs):
        self.calls.append((inputs, kwargs))
        n = len(kwargs.get("pixel_values", kwargs.get("images", inputs)))
        return SimpleNamespace(logits=torch.zeros(n, 1, 1))

    def predict(self, source, **kwargs):
        self.calls.append((source, kwargs))
        return [object() for _ in source]

    def test_step(self, inputs):
        return self(inputs)

    def generate(self, **kwargs):
        self.calls.append((None, kwargs))
        return torch.zeros(len(kwargs["pixel_values"]), 2, dtype=torch.long)

    def decode_predictions(self, raw, prepared):
        return raw

    def set_classes(self, names):
        self.names = dict(enumerate(names))


class Inputs:
    def __init__(self, kind):
        self.kind = kind
        self.calls = []

    def __call__(self, value, **kwargs):
        self.calls.append(kwargs)
        if self.kind == "tensorflow":
            return {"images": torch.zeros(len(value), 8, 8, 3, dtype=torch.uint8)}
        return value

    def model_device_dtype(self, model):
        return "cpu", torch.float32

    def inference_context(self, *args):
        return nullcontext()

    def sync(self, value, device):
        return value


class Prompt:
    def __init__(self, kind):
        self.kind = kind

    def prepare(self, prompt, names=None):
        names = names or {0: "cat"}
        if self.kind == "grounded":
            return names, "cat."
        if self.kind in {"locate", "world"}:
            return names, list(names.values())
        return names, None

    def __call__(self, prompt, **kwargs):
        return "<OD>", None

    def format(self, value):
        return "Locate " + value


class Processor:
    def __call__(self, images=None, text=None, **kwargs):
        n = len(images)
        return {
            "pixel_values": torch.zeros(n, 3, 8, 8),
            "input_ids": torch.zeros(n, 2, dtype=torch.long),
            "attention_mask": torch.ones(n, 2, dtype=torch.long),
            "image_grid_hws": None,
        }

    def py_apply_chat_template(self, messages, **kwargs):
        return "question"

    def process_vision_info(self, messages):
        return [messages[0]["content"][0]["image"]], None

    def post_process_object_detection(self, outputs, **kwargs):
        return [object() for _ in outputs.logits]

    def post_process_grounded_object_detection(self, outputs, **kwargs):
        return [object() for _ in outputs.logits]

    def batch_decode(self, outputs, **kwargs):
        return ["answer" for _ in outputs]

    def post_process_generation(self, answer, **kwargs):
        return {"<OD>": {"bboxes": [[1, 2, 8, 9]], "labels": ["cat"]}}


def fixture(name):
    kind = ADAPTERS[name]
    model = type(name, (), {})()
    model.model = Native()
    model.forward = Mock(side_effect=AssertionError("raw must bypass wrapper.forward"))
    model.metadata = {
        "model": {"device": None, "dtype": None, "device_map": None, "weights": None},
        "post": {"threshold": 0.25, "iou": 0.5},
        "processor": {},
        "generation": {"max_new_tokens": 4},
    }
    model.names = {0: "cat", 1: "dog"}
    model.prompt_hook = Prompt(kind)
    model.transform_hook = lambda images: images
    model.input_hook = Inputs(kind)
    model.processor = Processor()
    model.tokenizer = object()
    model._revision = "test"
    model._prepare_inputs = lambda inputs: (
        np.zeros((len(inputs), 8, 8, 3), dtype=np.float32),
        None,
    )
    model.signature = lambda **inputs: model.model(**inputs)

    def output(images, raw, **kwargs):
        return build_detections(
            images,
            [
                {
                    "boxes": [[1, 2, 8, 9]],
                    "scores": [0.9],
                    "labels": ["cat"],
                    "class_ids": [0],
                }
                for _ in images
            ],
            names=model.names,
        )

    model.output_hook = output
    return model


class TestRepresentativeAdapters(unittest.TestCase):
    def test_every_registered_family_has_an_adapter(self):
        families = {
            entry["class"].rsplit(".", 1)[-1] for entry in _get_registry().values()
        }
        self.assertEqual(families, set(ADAPTERS))

    def test_all_families_use_native_calls_and_restore_decoder(self):
        images = [Image.new("RGB", (20, 10)), Image.new("RGB", (30, 15))]
        for name in ADAPTERS:
            with (
                self.subTest(family=name),
                patch.dict(
                    "sys.modules", {"paddle": SimpleNamespace(no_grad=nullcontext)}
                ),
            ):
                model = fixture(name)
                trace = StageTiming(model)
                adapter = NativeAdapter(model)
                batch = adapter.prepare(images, "cat", trace)
                raw = batch.call()
                frames = batch.convert(raw)
                self.assertEqual(len(frames), 2)
                self.assertEqual(
                    [frame.image_size for frame in frames], [(20, 10), (30, 15)]
                )
                self.assertTrue(model.model.calls)
                self.assertEqual(
                    trace.report()["stages"]["native_call"]["status"], "MEASURED"
                )
                self.assertEqual(
                    model.model.prediction_decoder.confidence_threshold, 0.1
                )
                self.assertEqual(model.model.prediction_decoder.iou_threshold, 0.9)
                model.forward.assert_not_called()
