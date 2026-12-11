"""Representative path parity, stage profiling, accuracy and resumable runs."""

from contextlib import nullcontext
import importlib
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import v2

from klygo import files, models
from klygo.models.detection.results import Box, Detection, Detections
from klygo.models.detection.base import Detector
from klygo.models.detection.detectors.torch_tiny_yolov2 import TorchTinyYOLOV2Detect
from klygo.models.detection.hooks import (
    ClassPrompt,
    TorchImageBatchTransform,
    TorchImageInput,
    DenseDetectionOutput,
)
from klygo.models._benchmark_accuracy import accuracy
from klygo.models._benchmark_timing import StageTiming

orchestrator = importlib.import_module("klygo.models.benchmark")


class DenseNative(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        value = torch.tensor(
            [[[0.1, 0.2, 0.5, 0.7, 0.9]]],
            device=self.anchor.device,
            dtype=self.anchor.dtype,
        )
        return value.repeat(len(inputs), 1, 1)


class RepresentativeDetector(TorchTinyYOLOV2Detect):
    def __init__(self, metadata=None, **kwargs):
        Detector.__init__(
            self,
            metadata=metadata
            or {
                "model_id": "representative-fixture",
                "class": __name__ + ".RepresentativeDetector",
                "details": {
                    "name": "Representative fixture",
                    "backend": "PyTorch",
                    "library": "torch",
                    "task": "Object-Detection",
                },
                "flags": {"model": False, "post": True},
                "priority": {"post": ["threshold"]},
                "model": {"device": "cpu", "dtype": "float32", "device_map": None},
                "post": {"threshold": 0.0},
            },
            **kwargs,
        )
        self.model = DenseNative()
        options = self.metadata["model"]
        self.model.to(
            device=options.get("device"),
            dtype=getattr(torch, options.get("dtype") or "float32"),
        ).eval()
        self.names = {0: "cat"}
        self.prompt_hook = ClassPrompt()
        self.transform_hook = TorchImageBatchTransform(
            processor=v2.Compose(
                [
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Resize((32, 32), antialias=False),
                ]
            )
        )
        self.input_hook = TorchImageInput()
        self.output_hook = DenseDetectionOutput()


class TestRepresentative(unittest.TestCase):
    def setUp(self):
        self.model = RepresentativeDetector()
        self.images = [
            Image.new("RGB", size, "white") for size in [(20, 10), (30, 15), (20, 10)]
        ]
        self.target = Detections(
            [
                Detection(
                    [Box([0.1 * w, 0.2 * h, 0.5 * w, 0.7 * h], label="cat")],
                    source_id=f"target-{i}",
                    image_size=(w, h),
                    source=image,
                )
                for i, image in enumerate(self.images)
                for w, h in [image.size]
            ]
        )

    def run_benchmark(self, **kwargs):
        return self.model.benchmark(
            self.images,
            target=self.target,
            preset="representative",
            iterations=1,
            warmup=0,
            batch=2,
            verbose=False,
            **kwargs,
        )

    def test_all_paths_map_and_stages_with_real_torch_model(self):
        report = self.run_benchmark()
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["cases"]), 5)
        for row in report["cases"]:
            data = row["details"]
            self.assertAlmostEqual(data["accuracy"]["map_score"]["map"], 1.0, places=5)
            self.assertEqual(data["images"], 3)
            self.assertGreater(data["throughput_images_per_second"]["mean"], 0)
            self.assertEqual(
                data["profile"]["stages"]["native_call"]["status"], "MEASURED"
            )
        self.assertIsInstance(self.model.model, DenseNative)
        self.assertIsInstance(self.model.input_hook, TorchImageInput)

    def test_output_saving_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            first = self.run_benchmark(save=root, save_outputs=True, paths=["raw"])
            self.assertTrue(first["passed"], first)
            self.assertEqual(len(files.find(files.path(root) / "outputs", "*.png")), 3)
            calls = self.model.model.calls
            second = self.run_benchmark(
                save=root,
                save_outputs=True,
                paths=["raw"],
                resume=True,
                max_log_lines=3,
                log_interval=0.1,
            )
            self.assertEqual(first["cases"], second["cases"])
            self.assertEqual(self.model.model.calls, calls)
            self.target[0][0].box = (1, 1, 8, 8)
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.run_benchmark(
                    save=root, save_outputs=True, paths=["raw"], resume=True
                )

    def test_raw_native_profile_excludes_evaluation_conversion(self):
        report = self.run_benchmark(paths=["raw", "native"], stream=False)
        self.assertTrue(report["passed"], report)
        for row in report["cases"]:
            profile = row["details"]["profile"]
            self.assertFalse(profile["evaluation_conversion_profiled"])
            self.assertEqual(profile["stages"]["output_conversion"]["calls"], 2)
            self.assertEqual(profile["stages"]["native_call"]["calls"], 2)

    def test_reloadable_metadata_orchestrator_and_target_serialization(self):
        report = models.benchmark(
            self.model.metadata.to_dict(),
            source=self.images,
            target=self.target,
            preset="representative",
            iterations=1,
            warmup=0,
            paths=["raw"],
            verbose=False,
        )
        self.assertTrue(report["passed"], report)
        self.assertEqual(
            report["cases"][0]["report"]["manifest"]["data"]["image_count"], 3
        )

    def test_scoreless_policy_does_not_mutate_objects(self):
        frame = Detection(
            [Box([1, 2, 5, 7], label="cat", score=0.3)],
            source_id="one",
            image_size=(20, 10),
            metadata={"confidence_available": False},
            source=self.images[0],
        )
        original = frame.to_dict()
        value = accuracy([frame], [frame])
        self.assertEqual(value["confidence_policy"], "equal_score_1.0_evaluation_copy")
        self.assertEqual(frame.to_dict(), original)
        self.assertAlmostEqual(value["map_score"]["map"], 1.0)

    def test_timing_proxy_restores_attributes_when_inference_raises(self):
        native = self.model.model
        with self.assertRaises(RuntimeError):
            with StageTiming(self.model).instrument(self.model):
                raise RuntimeError("profile failed")
        self.assertIs(self.model.model, native)
        self.assertNotIn("_pack_detection", self.model.__dict__)

    def test_preflight_requires_labels_and_valid_controls(self):
        for kwargs in (
            {"batch": 0},
            {"batch": []},
            {"iterations": 0},
            {"warmup": -1},
            {"paths": []},
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaises((ValueError, TypeError)),
            ):
                self.model.benchmark(
                    self.images, target=self.target, preset="representative", **kwargs
                )
        with self.assertRaises((ValueError, TypeError)):
            self.model.benchmark(
                self.images, preset="representative", iterations=1, warmup=0
            )

    def test_spawn_runtime_and_seed_grid_preserves_original(self):
        before = self.model.model
        report = self.model.benchmark(
            self.images,
            target=self.target,
            preset="representative",
            device=["cpu"],
            seed=[11, 12],
            paths=["raw"],
            iterations=1,
            warmup=0,
            timeout=90,
            verbose=False,
        )
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["cases"]), 2)
        self.assertIs(self.model.model, before)
        self.assertEqual(before.calls, 0)
        for row in report["cases"]:
            self.assertGreater(row["load_seconds"], 0)

    def test_warmup_restores_rng(self):
        import random

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state().clone()
        self.model.benchmark(
            self.images,
            target=self.target,
            preset="representative",
            paths=["raw"],
            warmup=2,
            iterations=1,
            verbose=False,
        )
        self.assertEqual(random.getstate(), python_state)
        self.assertTrue(np.array_equal(np.random.get_state()[1], numpy_state[1]))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))

    def test_tensorflow_savedmodel_all_paths_and_signature_stage(self):
        import importlib.util

        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("TensorFlow is not installed")
        import tensorflow as tf

        class LocalModel(tf.Module):
            @tf.function(
                input_signature=[
                    tf.TensorSpec((None, 32, 32, 3), tf.uint8, name="images")
                ]
            )
            def serve(self, images):
                batch = tf.shape(images)[0]
                return {
                    "detection_boxes": tf.tile([[[0.2, 0.1, 0.7, 0.5]]], [batch, 1, 1]),
                    "detection_scores": tf.fill([batch, 1], 0.9),
                    "detection_classes": tf.ones([batch, 1]),
                    "num_detections": tf.ones([batch]),
                }

        with tempfile.TemporaryDirectory() as directory:
            native = LocalModel()
            tf.saved_model.save(
                native, directory, signatures={"serving_default": native.serve}
            )
            model = models.load(
                "tensorflow/ssd-mobilenet-v2-320-coco", directory=directory, class_names={1: "person"}
            )
            targets = Detections(
                [
                    Detection(
                        [Box(frame[0].box, label="person")],
                        source_id=frame.source_id,
                        image_size=frame.image_size,
                        source=image,
                    )
                    for frame, image in zip(self.target, self.images)
                ]
            )
            report = model.benchmark(
                self.images,
                target=targets,
                preset="representative",
                iterations=1,
                warmup=0,
                batch=2,
                verbose=False,
            )
            self.assertTrue(report["passed"], report)
            self.assertEqual(len(report["cases"]), 5)
            for row in report["cases"]:
                detail = row["details"]
                self.assertAlmostEqual(
                    detail["accuracy"]["map_score"]["map"], 1.0, places=5
                )
                self.assertEqual(detail["runtime_backend"], "tensorflow")
                self.assertEqual(
                    detail["profile"]["stages"]["native_call"]["status"], "MEASURED"
                )
