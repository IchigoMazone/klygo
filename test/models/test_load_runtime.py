"""Unified runtime requests remain metadata, with visible native backend application."""

import importlib
import importlib.util
import os
import tempfile
import gc
import weakref
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from klygo import files, models
from test.models.test_metadata import RecordingDetector
from test.models import test_prediction_backends as predictions


class MappedDetector(RecordingDetector):
    _supports_device_map = True


class TestLoadRuntime(unittest.TestCase):
    def test_priority_metadata_requests_and_export_roundtrip(self):
        module = importlib.import_module("klygo.models.load")
        registry = module._get_registry()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(module, "_resolve_class", return_value=MappedDetector),
        ):
            for key, entry in registry.items():
                name = next(iter(entry["option"])) if "option" in entry else key
                with self.subTest(name=name):
                    default = models.load(name)
                    for attribute in ("_device", "_dtype", "_device_map"):
                        self.assertFalse(hasattr(default, attribute))
                    self.assertIsNone(default.metadata.get("model", {}).get("device"))
                    self.assertIsNone(default.metadata.get("model", {}).get("dtype"))
                    self.assertIsNone(
                        default.metadata.get("model", {}).get("device_map")
                    )
                    loaded = models.load(name, device="cpu", dtype="float64")
                    self.assertEqual(
                        loaded.metadata.get("model", {}).get("device"), "cpu"
                    )
                    self.assertEqual(
                        loaded.metadata.get("model", {}).get("dtype"), "float64"
                    )
                    self.assertEqual(loaded.metadata.model.device, "cpu")
                    self.assertEqual(loaded.metadata.model.dtype, "float64")
                    destination = files.join(directory, "model.json")
                    loaded.export(destination, overwrite=True)
                    restored = models.load(destination)
                    self.assertEqual(
                        restored.metadata.get("model", {}).get("device"), "cpu"
                    )
                    self.assertEqual(
                        restored.metadata.get("model", {}).get("dtype"), "float64"
                    )
                    overridden = models.load(destination, dtype="float32")
                    self.assertEqual(
                        overridden.metadata.get("model", {}).get("dtype"), "float32"
                    )
                    self.assertEqual(
                        restored.metadata.get("model", {}).get("dtype"), "float64"
                    )
            mapped = models.load(
                "huggingface/grounding-dino-tiny", device_map="auto", dtype="float16"
            )
            self.assertEqual(mapped.metadata.get("model", {}).get("device_map"), "auto")
            self.assertEqual(mapped.metadata.model.device_map, "auto")
            self.assertIsNone(mapped.metadata.get("model", {}).get("device"))

    def test_registry_omits_config_and_names_placeholders(self):
        module = importlib.import_module("klygo.models.load")
        for name, entry in module._get_registry().items():
            with self.subTest(name=name):
                self.assertNotIn("config", entry["model"])
                self.assertNotIn("names", entry["model"])
                self.assertNotIn("config", entry["priority"]["model"])
                self.assertNotIn("names", entry["priority"]["model"])
        with patch.object(module, "_resolve_class", return_value=RecordingDetector):
            for name, entry in module._get_registry().items():
                name = next(iter(entry["option"])) if "option" in entry else name
                with (
                    self.subTest(name=name),
                    self.assertRaisesRegex(ValueError, "names are derived"),
                ):
                    models.load(name, model_names={0: "custom"})
            with self.assertRaisesRegex(ValueError, "names are derived"):
                models.load(
                    {**entry, "model": {**entry["model"], "names": {0: "custom"}}}
                )
        with self.assertRaises(ValueError):
            models.load("detectron2/faster-rcnn-r50-fpn", config="duplicate.yaml")
        with self.assertRaises(ValueError):
            models.load("detectron2/faster-rcnn-r50-fpn", names={0: "custom"})

    def test_custom_yolo_checkpoint_retains_canonical_runtime_defaults(self):
        module = importlib.import_module("klygo.models.load")
        with patch.object(module, "_resolve_class", return_value=RecordingDetector):
            default = models.load("custom.pt")
            self.assertIsNone(default.metadata.model.device)
            self.assertIsNone(default.metadata.model.dtype)
            requested = models.load("custom.pt", device="cpu", dtype="float16")
            self.assertEqual(requested.metadata.model.weights, "custom.pt")
            self.assertEqual(requested.metadata.model.dtype, "float16")
            self.assertEqual(requested.metadata.model.device, "cpu")

    def test_runtime_conflicts_and_unsupported_map(self):
        module = importlib.import_module("klygo.models.load")
        with patch.object(module, "_resolve_class", return_value=RecordingDetector):
            for options in (
                {"device": "cpu", "model_device": "cuda:0"},
                {"dtype": "float32", "model_dtype": "float16"},
                {"device_map": "auto"},
            ):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    models.load("ultralytics/yolo11n", **options)
        with patch.object(module, "_resolve_class", return_value=MappedDetector):
            with self.assertRaisesRegex(ValueError, "either device or device_map"):
                models.load(
                    "huggingface/grounding-dino-tiny", device="cpu", device_map="auto"
                )

    def test_in_memory_torch_model_and_native_changes(self):
        raw = torch.nn.Linear(2, 2)
        detector = models.load(raw, device="cpu", dtype="float64")
        self.assertIs(detector.model, raw)
        self.assertEqual(next(raw.parameters()).dtype, torch.float64)
        self.assertEqual(detector.metadata.model.dtype, "float64")
        raw.float()
        self.assertEqual(detector.metadata.get("model", {}).get("dtype"), "float64")
        self.assertEqual(next(raw.parameters()).dtype, torch.float32)
        self.assertFalse(hasattr(detector, "device"))
        self.assertFalse(hasattr(detector, "dtype"))
        self.assertIs(models.load(detector), detector)
        with self.assertRaises(ValueError):
            models.load(detector, device="cpu")

    def test_real_torch_tiny_precision_and_input_alignment(self):
        detector = models.load(
            "torch/tiny-yolov2-voc", device="cpu", dtype="float64", image_size=32
        )
        image = Image.new("RGB", (16, 12))
        raw = detector.predict(image, native=True, verbose=False)
        self.assertEqual(raw.dtype, torch.float64)
        self.assertEqual(str(raw.device), "cpu")
        report = detector.benchmark(image, iterations=2, warmup=1)
        self.assertEqual(
            report["load_options"],
            {"device": "cpu", "dtype": "float64", "device_map": None},
        )
        self.assertGreater(report["latency_avg_ms"], 0)
        self.assertEqual(next(detector.model.parameters()).dtype, torch.float64)
        detector.model.float()
        self.assertEqual(detector.metadata.get("model", {}).get("dtype"), "float64")
        self.assertEqual(
            detector.predict(image, native=True, verbose=False).dtype, torch.float32
        )
        with self.assertRaises(ValueError):
            models.load("torch/tiny-yolov2-voc", device_map="auto")

    def test_sg_precision_is_applied_at_load_without_overriding_predict_flags(self):
        module = predictions.sg_module()
        native = predictions.NativeSG()
        with patch.object(module.sg_models, "get", return_value=native):
            detector = models.load(
                "super-gradients/yolo-nas-s", device="cpu", dtype="float16"
            )
        self.assertEqual(next(native.parameters()).dtype, torch.float16)
        raw = detector.predict(Image.new("RGB", (16, 12)), native=True, verbose=False)
        self.assertIs(raw, native.last)
        self.assertFalse(native.options["fp16"])
        for requested in ("bfloat16", "float64"):
            with (
                self.subTest(dtype=requested),
                patch.object(
                    module.sg_models, "get", return_value=predictions.NativeSG()
                ),
            ):
                detector = models.load("super-gradients/yolo-nas-s", dtype=requested)
                self.assertEqual(
                    next(detector.model.parameters()).dtype, getattr(torch, requested)
                )
        failure = TypeError("Native precision conversion failed")
        native.to = Mock(side_effect=failure)
        with patch.object(module.sg_models, "get", return_value=native):
            with self.assertRaises(TypeError) as raised:
                models.load("super-gradients/yolo-nas-s", dtype="float64")
        self.assertIs(raised.exception, failure)

    def test_rf_retains_only_precision_predictor_and_preserves_result(self):
        module = predictions.rf_module()
        native = predictions.NativeRF()
        predictor = predictions.NativeRF()
        native.inference = Mock(return_value=predictor)
        with patch.object(module, "RFDETRNano", return_value=native) as constructor:
            detector = models.load("rfdetr/nano", device="cpu", dtype="float16")
        constructor.assert_called_once_with(device="cpu")
        native.inference.assert_called_once_with(compile=False, dtype="float16")
        self.assertIs(detector.model, predictor)
        self.assertFalse(hasattr(detector, "predictor"))
        raw = detector.predict(Image.new("RGB", (16, 12)), native=True, verbose=False)
        self.assertIs(raw, predictor.last)

    def test_rf_source_weights_are_released_after_precision_snapshot(self):
        module = predictions.rf_module()
        sources = []

        def construct(**options):
            source = predictions.NativeRF(**options)
            sources.append(weakref.ref(source))
            source.inference = lambda **kwargs: predictions.NativeRF()
            return source

        with patch.object(module, "RFDETRNano", side_effect=construct):
            detector = models.load("rfdetr/nano", dtype="float16")
        gc.collect()
        self.assertIsNone(sources[0]())
        self.assertIsInstance(detector.model, predictions.NativeRF)
        self.assertEqual(detector.names, {0: "cat", 1: "dog"})

    @unittest.skipUnless(
        importlib.util.find_spec("ultralytics"), "Ultralytics is not installed"
    )
    def test_yolo_leaves_predictor_precision_defaults_and_reuses_it(self):
        from ultralytics import YOLO
        from klygo.models.detection.detectors import ultralytics_yolo as module

        native = YOLO("yolo11n.yaml")
        with patch.object(module, "YOLO", return_value=native):
            detector = models.load(
                "ultralytics/yolo11n", device="cpu", dtype="float32", imgsz=64
            )
        self.assertNotIn("half", native.overrides)
        self.assertNotIn("quantize", native.overrides)
        original_predict = native.predict
        outputs = []

        def predict(*args, **kwargs):
            self.assertNotIn("device", kwargs)
            self.assertNotIn("half", kwargs)
            self.assertNotIn("quantize", kwargs)
            outputs.append(original_predict(*args, **kwargs))
            return outputs[-1]

        image = Image.new("RGB", (64, 64))
        with patch.object(native, "predict", side_effect=predict):
            raw = detector.predict(image, native=True, threshold=1, verbose=False)
            self.assertIs(raw, outputs[-1])
            predictor = native.predictor
            managed = detector.predict(image, threshold=1, verbose=False)
        self.assertIs(native.predictor, predictor)
        self.assertEqual(managed.total_objects, 0)
        self.assertEqual(
            next(native.predictor.model.model.parameters()).dtype, torch.float32
        )

    @unittest.skipUnless(
        importlib.util.find_spec("ultralytics"), "Ultralytics is not installed"
    )
    def test_yolo_float16_applies_to_weights_and_native_controls_predict_precision(
        self,
    ):
        from ultralytics import YOLO
        from klygo.models.detection.detectors import ultralytics_yolo as module

        native = YOLO("yolo11n.yaml")
        with patch.object(module, "YOLO", return_value=native):
            detector = models.load(
                "ultralytics/yolo11n", device="cpu", dtype="float16", imgsz=64
            )
        self.assertNotIn("half", native.overrides)
        self.assertNotIn("quantize", native.overrides)
        self.assertEqual(next(native.model.parameters()).dtype, torch.float16)
        result = detector.predict(
            Image.new("RGB", (64, 64)), threshold=1, verbose=False
        )
        self.assertEqual(result.total_objects, 0)
        # CPU precision is chosen by Ultralytics, without rewriting the request.
        self.assertEqual(detector.metadata.model.dtype, "float16")
        parameter = next(native.predictor.model.model.parameters())
        self.assertEqual(
            parameter.dtype,
            torch.float16 if native.predictor.model.fp16 else torch.float32,
        )

    def test_hf_loader_receives_dtype_and_map_without_to(self):
        from klygo.models.detection.detectors import (
            huggingface_grounding_dino as module,
        )

        native = torch.nn.Linear(1, 1)
        native.to = Mock(wraps=native.to)
        with (
            patch.object(
                module.AutoProcessor, "from_pretrained", return_value=object()
            ),
            patch.object(
                module.AutoModelForZeroShotObjectDetection,
                "from_pretrained",
                return_value=native,
            ) as loader,
        ):
            detector = models.load(
                "huggingface/grounding-dino-tiny", dtype="float16", device_map="auto"
            )
        self.assertEqual(loader.call_args.kwargs["dtype"], "float16")
        self.assertNotIn("torch_dtype", loader.call_args.kwargs)
        self.assertEqual(loader.call_args.kwargs["device_map"], "auto")
        native.to.assert_not_called()
        self.assertEqual(detector.metadata.model.dtype, "float16")
        self.assertEqual(detector.metadata.model.device_map, "auto")

    def test_real_keras_tiny_placement_and_precision(self):
        if importlib.util.find_spec("keras") is None:
            self.skipTest("Keras is not installed")
        import keras

        previous = keras.config.dtype_policy()
        detector = models.load(
            "keras/tiny-yolov2-voc", device="cpu", dtype="float64", image_size=32
        )
        self.assertEqual(detector.model.compute_dtype, "float64")
        self.assertEqual(
            {variable.dtype for variable in detector.model.weights}, {"float64"}
        )
        raw = detector.predict(Image.new("RGB", (16, 12)), native=True, verbose=False)
        self.assertEqual(keras.ops.dtype(raw), "float64")
        self.assertEqual(keras.config.dtype_policy().name, previous.name)
        report = detector.benchmark(Image.new("RGB", (16, 12)), iterations=2, warmup=1)
        self.assertEqual(report["load_options"]["dtype"], "float64")
        self.assertEqual(report["runtime_backend"], "keras-" + keras.backend.backend())
        self.assertEqual(detector.model.compute_dtype, "float64")

    def test_real_saved_model_keeps_uint8_signature_and_fixed_float_variables(self):
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("TensorFlow is not installed")
        import tensorflow as tf

        class Native(tf.Module):
            def __init__(self):
                self.score = tf.Variable(0.8, dtype=tf.float32)

            @tf.function(
                input_signature=[
                    tf.TensorSpec([None, None, None, 3], tf.uint8, name="images")
                ]
            )
            def serve(self, images):
                return {
                    "detection_boxes": tf.constant([[[0.0, 0.0, 1.0, 1.0]]]),
                    "detection_scores": self.score[None, None],
                    "detection_classes": tf.ones([1, 1]),
                    "num_detections": tf.ones([1]),
                }

        with tempfile.TemporaryDirectory() as directory:
            original = Native()
            tf.saved_model.save(
                original, directory, signatures={"serving_default": original.serve}
            )
            detector = models.load(
                "tensorflow/ssd-mobilenet-v2-320-coco",
                directory=directory,
                class_names={1: "person"},
                device="cpu",
            )
            spec = next(iter(detector.signature.structured_input_signature[1].values()))
            self.assertEqual(spec.dtype, tf.uint8)
            self.assertTrue(
                all(
                    "CPU:0" in variable.device
                    for variable in detector.signature.variables
                )
            )
            self.assertEqual(
                detector.predict(
                    Image.new("RGB", (16, 12)), verbose=False
                ).total_objects,
                1,
            )
            report = detector.benchmark(
                Image.new("RGB", (16, 12)), iterations=2, warmup=1
            )
            self.assertGreater(report["latency_avg_ms"], 0)
            self.assertEqual(report["load_options"]["device"], "cpu")
            detector_f32 = models.load(
                "tensorflow/ssd-mobilenet-v2-320-coco",
                directory=directory,
                class_names={1: "person"},
                device="cpu",
                dtype="float32",
            )
            self.assertEqual(detector_f32.metadata["model"]["dtype"], "float32")
            with self.assertRaisesRegex(TypeError, "dtype"):
                models.load(
                    "tensorflow/ssd-mobilenet-v2-320-coco",
                    directory=directory,
                class_names={1: "person"},
                    dtype="float16",
                )


if __name__ == "__main__":
    unittest.main()
