"""Official text-detector contracts without downloading or executing remote code."""

from collections import UserDict
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from klygo import files, models
from klygo.models.detection.detectors import huggingface_locate_anything as locate_anything
from klygo.models.detection.detectors.huggingface_locate_anything import LocateAnythingDetect


class FakeProcessor:
    def __init__(self):
        self.calls = []
        self.text = None

    def py_apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"][1]["text"]

    def process_vision_info(self, messages):
        return [messages[0]["content"][0]["image"]], None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        self.text = kwargs["text"]
        return UserDict({"pixel_values": torch.ones(1, 3, 4, 4),
                         "input_ids": torch.ones(1, 3, dtype=torch.int64),
                         "attention_mask": torch.ones(1, 3, dtype=torch.int64),
                         "image_grid_hws": torch.ones(1, 2, dtype=torch.int64)})

    def post_process_grounded_object_detection(self, outputs, **kwargs):
        self.post_kwargs = kwargs
        self.predictions = [{"boxes": [[1, 2, 3, 4]], "scores": [.8],
                             "text_labels": [self.text[index].split(".")[0].strip()]}
                            for index in range(len(kwargs["target_sizes"]))]
        return self.predictions


class FakeModel:
    device = torch.device("cpu")
    dtype = torch.float32

    def __init__(self):
        self.generation = []
        self.response = "<box><100><200><700><800></box><|im_end|>"

    def to(self, device):
        self.requested_device = device
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        self.last_inputs = kwargs
        self.last_output = SimpleNamespace(logits=torch.zeros(1))
        return self.last_output

    def generate(self, **kwargs):
        self.generation.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class TestGroundingDino(unittest.TestCase):
    def setUp(self):
        from klygo.models.detection.detectors import huggingface_grounding_dino as grounding_dino
        self.processor, self.native = FakeProcessor(), FakeModel()
        metadata = {"model_id": "fake-dino", "backend": "Hugging Face",
                    "flags": {"model": False, "processor": True, "post": True},
                    "priority": {"post": ["threshold", "text_threshold"]},
                    "model": {"weights": None, "device": None, "dtype": "float32", "device_map": None}, "processor": {},
                    "post": {"threshold": .25, "text_threshold": .3}}
        with patch.object(grounding_dino.AutoProcessor, "from_pretrained", return_value=self.processor), patch.object(grounding_dino.AutoModelForZeroShotObjectDetection, "from_pretrained", return_value=self.native):
            self.model = grounding_dino.GroundingDinoDetect(metadata)
        self.image = Image.new("RGB", (20, 10))

    def test_normalization_reuse_batch_stream_and_processor_ids(self):
        first = self.model([self.image] * 2, prompt=[" DOG. ", "Cat"], batch=2, threshold=.5, verbose=False)
        self.assertEqual(self.model.predict_config["prompt"], ["dog", "cat"])
        self.assertEqual(self.processor.text, ["dog . cat."] * 2)
        self.assertEqual(self.processor.post_kwargs["input_ids"].dtype, torch.int64)
        self.assertNotIn("torch_dtype", self.native.last_inputs)
        stream = self.model([self.image] * 2, stream=True, verbose=False)
        self.model(self.image, prompt="bird", threshold=.7, verbose=False)
        self.assertEqual([item.labels for item in stream], [["dog"], ["dog"]])
        self.assertEqual(self.model.names, {0: "bird"})
        self.assertEqual(first[0].metadata["prompt"], ["dog", "cat"])
        self.assertEqual(first[0].metadata["threshold"], .5)
        native_res = self.model([self.image], prompt="dog", native=True, verbose=False)
        self.assertIs(native_res, self.native.last_output)
        dot_res = self.model([self.image], prompt="dog. cat.", verbose=False)
        self.assertEqual(self.model.predict_config["prompt"], ["dog", "cat"])
        self.assertEqual(self.model.names, {0: "dog", 1: "cat"})

    def test_prompt_names_and_saved_config_match_direct_hook_preparation(self):
        prompt = [" CAT . .\t", "cat", "DOG . "]
        expected_names, expected_text = self.model.prompt_hook.prepare(prompt)
        result = self.model(self.image, prompt=prompt, verbose=False)
        self.assertEqual(self.model.names, expected_names)
        self.assertEqual(self.processor.text, [expected_text])
        self.assertEqual(self.model.predict_config["prompt"], ["cat", "dog"])
        self.assertEqual(result[0].metadata["prompt"], ["cat", "dog"])

    def test_missing_and_cleared_prompts_raise_explicit_errors(self):
        with self.assertRaisesRegex(ValueError, "requires"):
            self.model(self.image)
        self.model(self.image, prompt="dog", verbose=False)
        before = self.model.predict_config
        with self.assertRaisesRegex(ValueError, "requires"):
            self.model(self.image, prompt=None)
        self.assertEqual(self.model.predict_config, before)

    def test_names_stay_prompt_only_when_results_add_labels(self):
        predictions = [
            {"boxes": [], "scores": [], "text_labels": []},
            {"boxes": [[1, 2, 3, 4]], "scores": [0.8], "text_labels": ["car"]},
            {
                "boxes": [[1, 2, 3, 4], [2, 3, 4, 5]],
                "scores": [0.8, 0.7],
                "text_labels": ["car", "bird"],
            },
        ]
        with patch.object(
            self.processor,
            "post_process_grounded_object_detection",
            return_value=predictions,
        ):
            results = self.model(
                [self.image] * 3,
                prompt=["dog", "cat"],
                batch=3,
                verbose=False,
            )

        self.assertEqual(self.model.names, {0: "dog", 1: "cat"})
        self.assertEqual(results[0].names, {})
        self.assertEqual(results[1].names, {2: "car"})
        self.assertEqual(results[2].names, {2: "car", 3: "bird"})
        previous_names = dict(results.names)

        self.model(self.image, prompt="horse", verbose=False)
        self.assertEqual(self.model.names, {0: "horse"})
        self.assertEqual(results.names, previous_names)

    def test_weight_override_keeps_the_model_id_architecture(self):
        from klygo.models.detection.detectors import huggingface_grounding_dino as grounding_dino

        metadata = {
            "model_id": "architecture-id",
            "flags": {"model": False, "processor": True, "post": True},
            "priority": {"model": ["weights"]},
            "model": {"weights": "compatible-weights", "device": None, "dtype": None, "device_map": None},
            "processor": {},
            "post": {"threshold": .25, "text_threshold": .3},
        }
        architecture = SimpleNamespace(model_type="grounding-dino")
        model_loader = Mock(return_value=FakeModel())
        with patch.object(
            grounding_dino.AutoConfig,
            "from_pretrained",
            return_value=architecture,
        ) as config_loader, patch.object(
            grounding_dino.AutoProcessor,
            "from_pretrained",
            return_value=FakeProcessor(),
        ), patch.object(
            grounding_dino.AutoModelForZeroShotObjectDetection,
            "from_pretrained",
            model_loader,
        ):
            detector = grounding_dino.GroundingDinoDetect(metadata)

        config_loader.assert_called_once_with("architecture-id")
        model_loader.assert_called_once_with(
            "compatible-weights",
            config=architecture,
            dtype=None,
            device_map=None,
        )
        detector(Image.new("RGB", (8, 8)), prompt="object", verbose=False)
        self.assertNotIn("weights", detector.model.last_inputs)


class TestLocateAnything(unittest.TestCase):
    def metadata(self, consent=True):
        entry = deepcopy(files.load("klygo/models/models.json", verbose=False)["huggingface/locate-anything-3b"])
        entry["model"]["trust_remote_code"] = consent
        return entry

    def make_model(self, weights=None, device_map=None):
        self.processor, self.native = FakeProcessor(), FakeModel()
        self.loader = Mock(return_value=self.native)
        self.transformers = SimpleNamespace(
            __version__="4.57.1",
            AutoConfig=SimpleNamespace(from_pretrained=Mock(return_value=SimpleNamespace(model_type="locateanything"))),
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=object())),
            AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=self.processor)),
            AutoModel=SimpleNamespace(from_pretrained=self.loader))
        metadata = self.metadata()
        metadata["model"]["weights"] = weights
        metadata["model"]["device_map"] = device_map
        with patch.object(locate_anything, "transformers", self.transformers), patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            return LocateAnythingDetect(metadata)

    def test_loader_consent_optional_dependency_version_and_family(self):
        with self.assertRaisesRegex(ValueError, "trust_remote_code"):
            LocateAnythingDetect(self.metadata(False))
        with patch.object(locate_anything, "transformers", SimpleNamespace(__version__="5.0")), self.assertRaisesRegex(ImportError, "4.57.1"):
            LocateAnythingDetect(self.metadata())
        entry = self.metadata()
        entry["model_id"] = "some-other-model"
        native_error = OSError("Native loader rejected the model identifier")
        transformers = SimpleNamespace(
            __version__="4.57.1",
            AutoConfig=SimpleNamespace(from_pretrained=Mock(side_effect=native_error)),
            AutoTokenizer=object(),
            AutoProcessor=object(),
            AutoModel=object(),
        )
        with patch.object(locate_anything, "transformers", transformers), patch.object(
            torch.cuda,
            "is_available",
            return_value=True,
        ), patch.object(
            torch.cuda,
            "is_bf16_supported",
            return_value=True,
        ), self.assertRaisesRegex(OSError, "Native loader rejected"):
            LocateAnythingDetect(entry)

    def test_pinned_loader_and_real_output_schema(self):
        model = self.make_model()
        self.assertEqual(self.loader.call_args.kwargs["revision"], "c32291ca5e996f5a7a485845b4f57a233936bba0")
        self.assertIsNone(self.loader.call_args.kwargs["dtype"])
        self.assertIsNone(self.loader.call_args.kwargs["device_map"])
        self.assertNotIn("torch_dtype", self.loader.call_args.kwargs)
        image = Image.new("RGB", (200, 100))
        result = model(image, prompt=["person", "car"], verbose=False)[0]
        self.assertEqual(result.boxes, [(20., 20., 140., 80.)] * 2)
        self.assertEqual(result.labels, ["person", "car"])
        self.assertFalse(result.metadata["confidence_available"])
        self.assertEqual(result[0].metadata["score_kind"], "presence_only")
        self.assertIsNone(result[0].metadata["native_score"])
        for call in self.native.generation:
            self.assertTrue(call["use_cache"])
            self.assertEqual(call["input_ids"].dtype, torch.int64)
        self.assertIn("person.", self.processor.calls[0]["text"][0])
        before = deepcopy(result.metadata)
        model(image, max_new_tokens=32, verbose=False)
        self.assertEqual(model.predict_config["max_new_tokens"], 32)
        self.assertEqual(result.metadata, before)

    def test_weight_override_uses_the_native_model_loader(self):
        self.make_model("compatible-weights")
        self.assertEqual(self.loader.call_args.args[0], "compatible-weights")

    def test_native_keeps_generation_response_and_managed_uses_text(self):
        model = self.make_model()
        image = Image.new("RGB", (200, 100))
        response = (self.native.response, object())
        self.native.response = response

        native = model(image, prompt="person", native=True, verbose=False)
        self.assertIs(native[0][0], response)

        managed = model(image, prompt="person", verbose=False)[0]
        self.assertEqual(managed.metadata["raw_answers"], [response[0]])
        self.assertEqual(managed.boxes, [(20., 20., 140., 80.)])

    def test_models_load_forwards_device_map_without_moving_the_model(self):
        self.processor, self.native = FakeProcessor(), FakeModel()
        self.loader = Mock(return_value=self.native)
        transformers = SimpleNamespace(
            __version__="4.57.1",
            AutoConfig=SimpleNamespace(from_pretrained=Mock(return_value=SimpleNamespace(model_type="locateanything"))),
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=object())),
            AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=self.processor)),
            AutoModel=SimpleNamespace(from_pretrained=self.loader),
        )
        with patch.object(locate_anything, "transformers", transformers), patch.object(
            torch.cuda,
            "is_available",
            return_value=True,
        ), patch.object(
            torch.cuda,
            "is_bf16_supported",
            return_value=True,
        ):
            loaded = models.load(
                "huggingface/locate-anything-3b",
                dtype="float16",
                device_map="auto",
                model_trust_remote_code=True,
            )

        self.assertIsInstance(loaded, LocateAnythingDetect)
        self.assertEqual(self.loader.call_args.kwargs["dtype"], "float16")
        self.assertNotIn("torch_dtype", self.loader.call_args.kwargs)
        self.assertEqual(self.loader.call_args.kwargs["device_map"], "auto")
        self.assertEqual(loaded.metadata.model.dtype, "float16")
        self.assertFalse(hasattr(self.native, "requested_device"))

    def test_empty_malformed_coordinates_and_options(self):
        model = self.make_model()
        image = Image.new("RGB", (20, 10))
        for response in ("None", "<box>None</box><|im_end|>"):
            self.native.response = response
            self.assertEqual(model(image, prompt="dog", verbose=False).total_objects, 0)
        for response in ("<box><1><2>", "<box><1001><2><9><8></box>",
                         "<box><9><2><1><8></box>", "unstructured text", 3):
            self.native.response = response
            with self.subTest(response=response), self.assertRaises((ValueError, TypeError)):
                model(image, prompt="dog", verbose=False)
        for kwargs in ({"threshold": .5}, {"generation_mode": "invalid"},
                       {"max_new_tokens": 0}, {"temperature": float("nan")}, {"prompt": "<box>"}):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                model(image, verbose=False, **kwargs)

    def test_benchmark_failure_and_reset(self):
        model = self.make_model()
        image = Image.new("RGB", (20, 10))
        model(image, prompt="dog", verbose=False)
        before = model.predict_config
        model.benchmark(image, prompt="cat", max_new_tokens=16, iterations=1, warmup=0)
        self.assertEqual(model.predict_config, before)
        self.assertEqual(model.names, {0: "dog"})
        self.native.response = RuntimeError("generation failed")
        with self.assertRaises(RuntimeError):
            model.benchmark(image, prompt="cat", iterations=1, warmup=0)
        self.assertEqual(model.predict_config, before)
        self.assertEqual(model.names, {0: "dog"})


if __name__ == "__main__":
    unittest.main()
