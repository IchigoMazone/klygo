"""Public benchmark delegation, compatibility, persistence and process isolation."""

from copy import deepcopy
import importlib
import random
import tempfile
import time
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from klygo import files, models
from klygo.models.detection import results as outputs

orchestrator = importlib.import_module("klygo.models.benchmark")


class BenchmarkDetector(models.Detector):
    """Deterministic backend suitable for real pipeline and spawned-worker tests."""

    def __init__(self, metadata=None, **kwargs):
        super().__init__(
            metadata=metadata
            or {
                "model_id": "benchmark-fixture",
                "flags": {"model": False, "post": True},
                "model": {},
                "post": {"threshold": 0.25},
                "priority": {"post": ["threshold"]},
            },
            **kwargs,
        )
        self.calls = 0

    def forward(self, images, prompt=None, native=False, **kwargs):
        self.calls += 1
        if self.metadata.get("model", {}).get("delay"):
            time.sleep(self.metadata["model"]["delay"])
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


class TestBenchmark(unittest.TestCase):

    def setUp(self):
        self.model = BenchmarkDetector()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.images = [Image.new("RGB", (32, 32), (i, i, i)) for i in range(16)]
        self.video = files.path(temporary.name) / "video.avi"
        import cv2

        writer = cv2.VideoWriter(
            str(self.video), cv2.VideoWriter_fourcc(*"MJPG"), 8, (32, 32)
        )
        self.assertTrue(writer.isOpened())
        try:
            for i in range(32):
                writer.write(np.full((32, 32, 3), i, dtype=np.uint8))
        finally:
            writer.release()

    def test_all_compatibility_modules_and_nsp_contracts(self):
        self.model.predict(Image.new("RGB", (16, 16)), threshold=0.7, verbose=False)
        before = deepcopy(self.model.predict_config)
        report = self.model.benchmark(
            preset="compatibility",
            verbose=False,
            video_source=self.video,
            source=self.images,
        )
        self.assertTrue(report["passed"], report["cases"])
        self.assertEqual(report["counts"]["EXPECTED_ERROR"], 10)
        self.assertEqual(report["counts"]["UNSUPPORTED"], 3)
        self.assertTrue(report["coverage"]["full_l1_coverage"])
        cases = {r["id"]: r for r in report["cases"]}
        self.assertEqual(cases["outputs/images_16"]["details"]["frames"], 16)
        self.assertEqual(cases["outputs/video_32"]["details"]["frames"], 32)
        self.assertEqual(
            cases["sampling/stride_2"]["details"]["frame_indices"],
            list(range(0, 32, 2)),
        )
        self.assertEqual(self.model.predict_config, before)

    def test_resume_reuses_passes_and_rejects_changed_inputs(self):
        images = [Image.new("RGB", (16, 16), (i, i, i)) for i in range(16)]
        with tempfile.TemporaryDirectory() as root:
            save = files.path(root) / "run"
            first = self.model.benchmark(
                images,
                preset="compatibility",
                modules=["modes"],
                save=save,
                verbose=False,
                video_source=self.video,
            )
            calls = self.model.calls
            second = self.model.benchmark(
                images,
                preset="compatibility",
                modules=["modes"],
                save=save,
                resume=True,
                verbose=False,
                video_source=self.video,
            )
            reusable = {"PASS", "EXPECTED_ERROR"}
            self.assertEqual(
                [r for r in first["cases"] if r["status"] in reusable],
                [r for r in second["cases"] if r["status"] in reusable],
            )
            self.assertEqual(calls, self.model.calls)
            with self.assertRaises(FileExistsError):
                self.model.benchmark(
                    images,
                    preset="compatibility",
                    save=save,
                    verbose=False,
                    video_source=self.video,
                )
            images[0] = Image.new("RGB", (16, 16), "red")
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.model.benchmark(
                    images,
                    preset="compatibility",
                    modules=["modes"],
                    save=save,
                    resume=True,
                    verbose=False,
                    video_source=self.video,
                )

    def test_paddle_like_state_fingerprint_does_not_import_torch(self):
        from klygo.models._benchmark import _weights
        from types import SimpleNamespace

        class Tensor:
            shape = (2,)
            dtype = "float32"

            def __init__(self):
                self.values = np.array([1, 2], dtype=np.float32)

            def detach(self):
                raise AssertionError("Torch conversion applied to a foreign tensor")

            def numpy(self):
                return self.values

        tensor = Tensor()
        model = SimpleNamespace(
            model=SimpleNamespace(state_dict=lambda: {"weights": tensor})
        )
        with patch.dict("sys.modules", {"torch": None}):
            first = _weights(model)
            self.assertEqual(_weights(model), first)
            tensor.values[0] = 3
            self.assertNotEqual(_weights(model), first)
        self.assertEqual(first["kind"], "state_dict")

    def test_unexpected_errors_are_not_unsupported(self):
        with patch.object(
            self.model, "forward", side_effect=ValueError("backend regression")
        ):
            report = self.model.benchmark(
                preset="compatibility",
                modules=["modes"],
                verbose=False,
                video_source=self.video,
                source=self.images,
            )
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["FAIL"], 6)
        self.assertEqual(report["counts"]["EXPECTED_ERROR"], 10)

    def test_random_states_are_restored(self):
        random.seed(123)
        np.random.seed(123)
        before = (random.getstate(), np.random.get_state())
        self.model.benchmark(
            preset="compatibility",
            modules=["loading"],
            verbose=False,
            video_source=self.video,
            source=self.images,
        )
        self.assertEqual(before[0], random.getstate())
        np.testing.assert_array_equal(before[1][1], np.random.get_state()[1])

    def test_interrupted_case_is_checkpointed_and_rerun(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(self.model, "forward", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.model.benchmark(
                        preset="compatibility",
                        modules=["modes"],
                        save=root,
                        verbose=False,
                        video_source=self.video,
                        source=self.images,
                    )
            checkpoint = files.load(files.path(root) / "checkpoint.json", verbose=False)
            self.assertFalse(checkpoint["complete"])
            self.assertEqual(checkpoint["cases"][0]["status"], "INTERRUPTED")
            resumed = self.model.benchmark(
                preset="compatibility",
                modules=["modes"],
                save=root,
                resume=True,
                verbose=False,
                video_source=self.video,
                source=self.images,
            )
            self.assertTrue(resumed["passed"])

    def test_loaded_weights_are_part_of_resume_identity(self):
        import torch

        self.model.model = torch.nn.Linear(2, 2)
        with tempfile.TemporaryDirectory() as root:
            models.benchmark(
                [self.model],
                modules=["loading"],
                save=root,
                verbose=False,
                video_source=self.video,
                source=self.images,
            )
            with torch.no_grad():
                self.model.model.weight.add_(1)
            with self.assertRaisesRegex(ValueError, "manifest"):
                models.benchmark(
                    [self.model],
                    modules=["loading"],
                    save=root,
                    resume=True,
                    verbose=False,
                    video_source=self.video,
                    source=self.images,
                )

    def test_multi_resume_detects_directory_content_changes(self):
        with tempfile.TemporaryDirectory() as root:
            source = files.path(root) / "images"
            files.mkdir(source)
            for i in range(16):
                Image.new("RGB", (16, 16)).save(source / f"{i}.png")
            save = files.path(root) / "report"
            with patch.object(self.model, "benchmark", return_value={"passed": True}):
                models.benchmark(
                    [self.model],
                    source=source,
                    save=save,
                    verbose=False,
                    video_source=self.video,
                )
                Image.new("RGB", (16, 16), "red").save(source / "0.png")
                with self.assertRaisesRegex(ValueError, "manifest"):
                    models.benchmark(
                        [self.model],
                        source=source,
                        save=save,
                        resume=True,
                        verbose=False,
                        video_source=self.video,
                    )

    def test_credentials_are_not_stored_in_manifest(self):
        with patch.object(orchestrator, "_isolated", return_value={"status": "PASS"}):
            report = models.benchmark(
                ["candidate"],
                load_options={"candidate": {"model_token": "private-test-value"}},
                verbose=False,
                video_source=self.video,
                source=self.images,
            )
        self.assertNotIn("private-test-value", repr(report["manifest"]))

    def test_multi_latency_preserves_instance_api(self):
        report = models.benchmark(
            [self.model], preset=None, iterations=2, warmup=0, verbose=False
        )
        result = report["cases"][0]["report"]
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(result["images_per_iteration"], 1)

    def test_multi_invalid_suite_controls_never_load_models(self):
        for options in (
            {"modules": ["unknown"]},
            {"seed": True},
            {"iterations": True},
            {"warmup": False},
            {"batch": 2},
        ):
            with (
                self.subTest(options=options),
                patch.object(orchestrator, "_isolated") as worker,
            ):
                with self.assertRaises((TypeError, ValueError)):
                    models.benchmark(
                        ["yolov8n.pt"],
                        verbose=False,
                        **options,
                        video_source=self.video,
                        source=self.images,
                    )
                worker.assert_not_called()

    def test_exported_remote_code_configuration_requires_opt_in(self):
        with tempfile.TemporaryDirectory() as root:
            config = files.path(root) / "remote.json"
            files.save(
                config,
                {
                    "class": "klygo.models.detection.LocateAnythingDetect",
                    "model": {"trust_remote_code": True},
                },
                verbose=False,
            )
            with patch("klygo.models.load") as load:
                result = orchestrator._run(str(config), {}, {}, False)
            self.assertEqual(result["status"], "SKIPPED_POLICY")
            load.assert_not_called()

    def test_invalid_arguments_fail_before_inference(self):
        for options in (
            {"preset": "full"},
            {"preset": "compatibility", "iterations": 2},
            {"preset": "compatibility", "modules": ["unknown"]},
            {"preset": "compatibility", "batch": 2},
            {"preset": "compatibility", "seed": True},
            {"preset": "compatibility", "resume": True},
        ):
            with (
                self.subTest(options=options),
                self.assertRaises((TypeError, ValueError)),
            ):
                self.model.benchmark(
                    verbose=False,
                    **options,
                    video_source=self.video,
                    source=self.images,
                )
        with self.assertRaisesRegex(ValueError, "at least 2 images"):
            self.model.benchmark(
                [Image.new("RGB", (16, 16))],
                preset="compatibility",
                verbose=False,
                video_source=self.video,
            )
        self.assertEqual(self.model.calls, 0)

    def test_multi_model_delegates_once_per_model(self):
        other = BenchmarkDetector()
        other.model_id = "other"
        with patch.object(
            self.model, "benchmark", return_value={"passed": True}
        ) as first:
            with patch.object(
                other, "benchmark", return_value={"passed": True}
            ) as second:
                report = models.benchmark(
                    [self.model, other],
                    modules=["modes"],
                    verbose=False,
                    video_source=self.video,
                    source=self.images,
                )
        first.assert_called_once()
        second.assert_called_once()
        self.assertEqual(first.call_args.kwargs["modules"], ["modes"])
        self.assertEqual(report["counts"], {"PASS": 2})

    def test_multi_resume_does_not_reload_successful_models(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(
                self.model, "benchmark", return_value={"passed": True}
            ) as call:
                models.benchmark(
                    [self.model],
                    save=root,
                    verbose=False,
                    video_source=self.video,
                    source=self.images,
                )
                models.benchmark(
                    [self.model],
                    save=root,
                    resume=True,
                    verbose=False,
                    video_source=self.video,
                    source=self.images,
                )
            call.assert_called_once()

    def test_loading_failure_statuses_do_not_hide_backend_bugs(self):
        for error, status in (
            (ImportError("optional backend"), "SKIPPED_ENVIRONMENT"),
            (FileNotFoundError("checkpoint"), "SKIPPED_NOT_FOUND"),
            (ValueError("regression"), "FAIL"),
        ):
            with patch("klygo.models.load", side_effect=error):
                result = orchestrator._run("candidate", {}, {}, False)
            self.assertEqual(result["status"], status)

    def test_locate_anything_requires_explicit_opt_in(self):
        with patch("klygo.models.load") as load:
            result = orchestrator._run("huggingface/locate-anything-3b", {}, {}, False)
        load.assert_not_called()
        self.assertEqual(result["status"], "SKIPPED_POLICY")

    def test_registry_enumerates_only_71_concrete_candidates(self):
        candidates = orchestrator._candidates()
        self.assertEqual(len(candidates), 71)
        self.assertEqual(len(set(candidates)), 71)
        self.assertIn("huggingface/grounding-dino-tiny", candidates)
        self.assertNotIn("huggingface/grounding-dino-*", candidates)

    def test_spawned_worker_and_hard_timeout_release_process(self):
        metadata = self.model._metadata.to_dict()
        metadata["class"] = "test.models.test_benchmark.BenchmarkDetector"
        metadata["details"] = {
            "name": "Fixture",
            "task": "Object-Detection",
            "backend": "Custom",
            "library": "test",
        }
        with tempfile.TemporaryDirectory() as root:
            config = files.path(root) / "model.json"
            files.save(config, metadata, verbose=False)
            report = models.benchmark(
                [str(config)],
                modules=["modes"],
                timeout=30,
                verbose=False,
                video_source=self.video,
                source=self.images,
            )
            self.assertTrue(report["passed"], report)
            metadata["model"]["delay"] = 10
            files.save(config, metadata, overwrite=True, verbose=False)
            report = models.benchmark(
                [str(config)],
                modules=["modes"],
                timeout=0.1,
                verbose=False,
                video_source=self.video,
                source=self.images,
            )
            self.assertEqual(report["counts"], {"TIMEOUT": 1})


if __name__ == "__main__":
    unittest.main()
