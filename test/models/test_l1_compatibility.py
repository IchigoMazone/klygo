"""Acceptance tests for Level 1 (compatibility) benchmark refactor."""

from itertools import product
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import files, models
from klygo.models.detection import results as outputs
from test.models import test_benchmark as fixtures

orchestrator = fixtures.orchestrator


class ModelStreamDetector(models.Detector):
    """Test detector declaring registered backend model_stream capability."""

    def __init__(self, *, empty_boxes=False, fail_stream=False):
        super().__init__(
            metadata={
                "model_id": "model-stream-fixture",
                "flags": {"model": False, "post": True},
                "model": {"stream": False},
                "post": {"threshold": 0.25},
                "priority": {"post": ["threshold"]},
            },
            backend="Custom",
        )
        self.empty_boxes = empty_boxes
        self.fail_stream = fail_stream
        self.stream_closed = False
        self.stream_consumed = 0
        self.calls = []

    def forward(self, images, prompt=None, native=False, **kwargs):
        model_stream = bool(self.metadata.get("model", {}).get("stream", False))
        self.calls.append((images, native, model_stream))
        if native and model_stream:
            detector = self

            def gen():
                try:
                    detector.stream_consumed += 1
                    yield {"batch": 0}
                    if detector.fail_stream:
                        raise RuntimeError("backend stream failed")
                    detector.stream_consumed += 1
                    yield {"batch": 1}
                finally:
                    detector.stream_closed = True

            return gen()

        if self.empty_boxes:
            records = [
                {"boxes": [], "scores": [], "labels": [], "class_ids": []}
                for _ in images
            ]
        else:
            records = [
                {
                    "boxes": [[1, 2, 4, 5]],
                    "scores": [0.9],
                    "labels": ["object"],
                    "class_ids": [0],
                }
                for _ in images
            ]
        return records if native else outputs.build_detections(images, records)


class TestL1Compatibility(unittest.TestCase):
    setUp = fixtures.TestBenchmark.setUp

    def test_all_16_flag_masks_generate_2_power_k_unique_matrix_cases(self):
        for r, n, s, p in product((False, True), repeat=4):
            k = sum((r, n, s, p))
            with self.subTest(raw=r, native=n, stream=s, packed=p):
                report = self.model.benchmark(
                    self.images,
                    video_source=self.video,
                    preset="compatibility",
                    modules=["modes"],
                    raw=r,
                    native=n,
                    stream=s,
                    packed=p,
                    verbose=False,
                )
                self.assertTrue(report["passed"], report["cases"])
                matrix_cases = [
                    c
                    for c in report["cases"]
                    if c["id"].startswith("modes/r") and len(c["id"]) == len("modes/r0n0s0p0")
                ]
                self.assertEqual(len(matrix_cases), 2**k)
                self.assertEqual(len({c["id"] for c in matrix_cases}), 2**k)
                if k == 0:
                    self.assertEqual(matrix_cases[0]["id"], "modes/r0n0s0p0")
                    self.assertEqual(matrix_cases[0]["status"], "PASS")
                self.assertEqual(
                    report["coverage"]["enabled_axes"],
                    {"raw": r, "native": n, "stream": s, "packed": p},
                )
                self.assertEqual(report["coverage"]["full_l1_coverage"], False)

    def test_raw_only_and_native_only_execute_independently(self):
        raw_only = self.model.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["modes"],
            raw=True,
            native=False,
            stream=False,
            packed=False,
            verbose=False,
        )
        self.assertTrue(raw_only["passed"])
        by_id = {c["id"]: c for c in raw_only["cases"]}
        self.assertEqual(by_id["modes/r1n0s0p0"]["status"], "PASS")
        self.assertEqual(by_id["modes/raw_execution_locks"]["status"], "PASS")

        native_only = self.model.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["modes"],
            raw=False,
            native=True,
            stream=False,
            packed=False,
            verbose=False,
        )
        self.assertTrue(native_only["passed"])
        by_id_nat = {c["id"]: c for c in native_only["cases"]}
        self.assertEqual(by_id_nat["modes/r0n1s0p0"]["status"], "PASS")
        self.assertTrue(by_id_nat["modes/raw_execution_locks"]["disabled"])
        self.assertEqual(by_id_nat["modes/raw_execution_locks"]["status"], "SKIP")

    def test_disabled_features_never_run_in_unrelated_modules(self):
        report = self.model.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            raw=False,
            native=False,
            stream=False,
            packed=False,
            verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        by_id = {c["id"]: c for c in report["cases"]}
        for disabled_id in (
            "modes/raw_model_stream_off",
            "modes/raw_model_stream_on",
            "modes/raw_execution_locks",
            "sources/lazy_stream",
            "outputs/video_32",
            "outputs/packed_parity",
            "cleanup/early_stream_close",
        ):
            self.assertEqual(by_id[disabled_id]["status"], "SKIP", disabled_id)
            self.assertTrue(by_id[disabled_id].get("disabled"), disabled_id)
        self.assertGreater(report["coverage"]["disabled"], 0)
        self.assertFalse(report["coverage"]["full_l1_coverage"])

    def test_backend_model_stream_belongs_to_raw_and_closes_on_completion_and_error(self):
        det = ModelStreamDetector()
        report = det.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["modes"],
            verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        by_id = {c["id"]: c for c in report["cases"]}
        self.assertEqual(by_id["modes/raw_model_stream_off"]["status"], "PASS")
        self.assertEqual(by_id["modes/raw_model_stream_on"]["status"], "PASS")
        self.assertEqual(by_id["modes/raw_model_stream_on"]["details"]["batches"], 2)
        self.assertEqual(by_id["modes/native_model_stream_rejected"]["status"], "EXPECTED_ERROR")
        self.assertEqual(det.stream_consumed, 2)
        self.assertTrue(det.stream_closed)

        # Verify generator is closed even when backend stream raises
        failing = ModelStreamDetector(fail_stream=True)
        fail_report = failing.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["modes"],
            verbose=False,
        )
        self.assertFalse(fail_report["passed"])
        fail_by_id = {c["id"]: c for c in fail_report["cases"]}
        self.assertEqual(fail_by_id["modes/raw_model_stream_on"]["status"], "FAIL")
        self.assertTrue(failing.stream_closed)

    def test_empty_valid_detections_pass_in_managed_mode(self):
        det = ModelStreamDetector(empty_boxes=True)
        report = det.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["outputs"],
            stream=False,
            packed=False,
            verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        by_id = {c["id"]: c for c in report["cases"]}
        self.assertEqual(by_id["outputs/images_16"]["status"], "PASS")
        self.assertEqual(by_id["outputs/images_16"]["details"]["objects"], 0)

    def test_reject_invalid_rnsp_flags_and_l1_sequences_before_loading(self):
        for bad_flag in (None, [True], (False,), 1, "true"):
            for key in ("raw", "native", "stream", "packed"):
                with self.subTest(key=key, val=bad_flag):
                    with self.assertRaises(TypeError):
                        self.model.benchmark(
                            self.images,
                            video_source=self.video,
                            preset="compatibility",
                            verbose=False,
                            **{key: bad_flag},
                        )
                    with self.assertRaises(TypeError):
                        models.benchmark(
                            "candidate",
                            source=self.images,
                            video_source=self.video,
                            preset="compatibility",
                            verbose=False,
                            **{key: bad_flag},
                        )

        with patch.object(orchestrator, "_isolated") as run:
            for bad_kwargs in (
                {"seed": [7, 13]},
                {"seed": None},
                {"device": ["cpu", "cuda:0"]},
                {"dtype": ["float32", "float16"]},
                {"device_map": [None, "auto"]},
                {"load_options": {"candidate": {"device": ["cpu", "cuda:0"]}}},
            ):
                with self.subTest(bad_kwargs=bad_kwargs):
                    with self.assertRaises((TypeError, ValueError)):
                        models.benchmark(
                            "candidate",
                            source=self.images,
                            video_source=self.video,
                            preset="compatibility",
                            verbose=False,
                            **bad_kwargs,
                        )
            run.assert_not_called()

    def test_mapping_device_map_accepted_and_masks_device_in_l1(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = models.benchmark(
                "candidate",
                source=self.images,
                video_source=self.video,
                preset="compatibility",
                device="cuda:0",
                dtype="float16",
                device_map={"": 0},
                verbose=False,
            )
        self.assertTrue(report["passed"])
        self.assertEqual(run.call_count, 1)
        runtime = report["cases"][0]["runtime"]
        self.assertIsNone(runtime["device"])
        self.assertEqual(runtime["dtype"], "float16")
        self.assertEqual(runtime["device_map"], {"": 0})

    def test_manifest_rejects_changed_flags_and_resumes_matching_run(self):
        with tempfile.TemporaryDirectory() as root:
            save = files.path(root) / "l1"
            first = self.model.benchmark(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["modes"],
                raw=True,
                native=True,
                stream=False,
                packed=True,
                save=save,
                verbose=False,
            )
            self.assertEqual(
                first["manifest"]["compatibility_flags"],
                {"raw": True, "native": True, "stream": False, "packed": True},
            )
            calls = self.model.calls
            resumed = self.model.benchmark(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["modes"],
                raw=True,
                native=True,
                stream=False,
                packed=True,
                save=save,
                resume=True,
                verbose=False,
            )
            self.assertEqual(calls, self.model.calls)
            self.assertEqual(resumed["coverage"], first["coverage"])
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.model.benchmark(
                    self.images,
                    video_source=self.video,
                    preset="compatibility",
                    modules=["modes"],
                    raw=True,
                    native=False,
                    stream=False,
                    packed=True,
                    save=save,
                    resume=True,
                    verbose=False,
                )

    def test_yolo_world_default_vocabulary_avoids_repeated_set_classes_in_l1(self):
        from klygo.models.detection.hooks import TextPrompt

        class FakeYOLOWorldBackend:
            def __init__(self):
                self.names = {0: "person", 1: "car", 2: "dog"}
                self.set_classes_calls = []

            def set_classes(self, classes):
                self.set_classes_calls.append(list(classes))
                self.names = {i: c for i, c in enumerate(classes)}

        class FakeYOLOWorldDetect(models.Detector):
            def __init__(self):
                super().__init__(
                    metadata={
                        "model_id": "fake-yolo-world",
                        "flags": {"model": False, "post": True},
                        "model": {"default_classes": ["person", "car", "dog"]},
                        "post": {"threshold": 0.25},
                        "priority": {"post": ["threshold"]},
                    },
                    backend="Ultralytics",
                )
                self.model = FakeYOLOWorldBackend()
                self.prompt_hook = TextPrompt(allow_none=True)

            def forward(self, images, prompt=None, native=False, **kwargs):
                names, classes = self.prompt_hook.prepare(
                    prompt, names=dict(enumerate(self.metadata["model"]["default_classes"]))
                )
                if list(self.model.names.values()) != classes:
                    self.model.set_classes(classes)
                records = [
                    {"boxes": [[1, 2, 4, 5]], "scores": [0.9], "labels": [names[0]], "class_ids": [0]}
                    for _ in images
                ]
                return records if native else outputs.build_detections(images, records, names=names)

        det = FakeYOLOWorldDetect()
        report = det.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["modes", "outputs", "prompts"],
            verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        # set_classes is only exercised in prompts/* (not repeated on every modes/outputs case)
        self.assertLessEqual(len(det.model.set_classes_calls), 8)

    def test_device_map_auto_evaluates_actual_placement_when_hf_device_map_absent(self):
        import torch

        class FakeMappedDetector(models.Detector):
            _supports_device_map = True

            def __init__(self, metadata=None, **kwargs):
                super().__init__(
                    metadata=metadata
                    or {
                        "model_id": "fake-florence-mapped",
                        "flags": {"model": False, "post": True},
                        "model": {"device_map": None, "device": "cpu"},
                        "post": {},
                    },
                    backend="Hugging Face",
                )
                self.model = torch.nn.Linear(2, 2)

            def forward(self, images, prompt=None, native=False, **kwargs):
                records = [
                    {"boxes": [[1, 2, 4, 5]], "scores": [0.9], "labels": ["object"], "class_ids": [0]}
                    for _ in images
                ]
                return records if native else outputs.build_detections(images, records)

        det = FakeMappedDetector()
        with patch("klygo.models.load", return_value=FakeMappedDetector()):
            report = det.benchmark(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["device_map"],
                verbose=False,
            )
        self.assertTrue(report["passed"], report["cases"])
        dm_case = report["cases"][0]
        self.assertEqual(dm_case["id"], "device_map/auto")
        self.assertEqual(dm_case["status"], "PASS")
        self.assertEqual(dm_case["details"]["actual_devices"], ["cpu"])
        self.assertIsNone(dm_case["details"]["hf_device_map"])


if __name__ == "__main__":
    unittest.main()
