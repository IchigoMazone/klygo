"""Runtime combinations, resume isolation, per-model overrides and fresh workers."""

from copy import deepcopy
import tempfile
import unittest
from unittest.mock import patch

from klygo import files, models
from test.models import test_benchmark as fixtures

orchestrator = fixtures.orchestrator


class RuntimeDetector(fixtures.BenchmarkDetector):
    def __init__(self, metadata=None, **kwargs):
        import torch

        super().__init__(metadata=metadata, **kwargs)
        options = self.metadata["model"]
        self.model = torch.nn.Linear(1, 1).to(
            device=options.get("device"),
            dtype=getattr(torch, options["dtype"]) if options.get("dtype") else None,
        )

    def benchmark(self, *args, **kwargs):
        import os

        report = super().benchmark(*args, **kwargs)
        report["worker_pid"] = os.getpid()
        report["parameter_dtype"] = str(next(self.model.parameters()).dtype)
        report["weights_sha256"] = [
            float(p.detach().sum().item()) for p in self.model.parameters()
        ]
        return report

    def forward(self, images, **kwargs):
        import torch

        parameter = next(self.model.parameters())
        with torch.no_grad():
            self.model(torch.ones(1, 1, device=parameter.device, dtype=parameter.dtype))
        return super().forward(images, **kwargs)


class TestRuntimeProfiles(unittest.TestCase):
    setUp = fixtures.TestBenchmark.setUp

    def suite(self, **kwargs):
        kwargs.setdefault("preset", None)
        call_kwargs = dict(
            source=self.images,
            verbose=False,
            **kwargs,
        )
        if kwargs["preset"] == "compatibility":
            call_kwargs["video_source"] = self.video
        return models.benchmark(["candidate"], **call_kwargs)

    def test_cartesian_devices_and_dtypes_plus_independent_maps(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = self.suite(
                device=["cpu", "cuda:0"],
                dtype=["float32", "float16"],
                device_map=[None, "auto"],
            )
        self.assertEqual(run.call_count, 6)
        profiles = [row["runtime"] for row in report["cases"]]
        self.assertEqual(sum(row["device_map"] == "auto" for row in profiles), 2)
        self.assertTrue(
            all(row["device"] is None for row in profiles if row["device_map"])
        )
        self.assertEqual(len({row["id"] for row in report["cases"]}), 6)
        self.assertEqual(report["coverage"], {"candidates": 1, "runs": 6, "passed": 6})
        for call, row in zip(run.call_args_list, profiles):
            self.assertEqual(
                call.args[1], {"model_" + key: value for key, value in row.items()}
            )

    def test_scalar_choices_and_no_dtype_whitelist(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = self.suite(device="cpu", dtype="native-defined-dtype")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(report["cases"][0]["id"], "candidate")
        self.assertEqual(run.call_args.args[1]["model_dtype"], "native-defined-dtype")

    def test_per_model_values_replace_common_axes_and_preserve_options(self):
        overrides = {
            "candidate": {
                "model": {"dtype": "float32", "weights": "checkpoint"},
                "model_device": "cpu",
            }
        }
        before = deepcopy(overrides)
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            self.suite(
                device=["cpu", "cuda:0"],
                dtype=["float32", "float16"],
                load_options=overrides,
            )
        self.assertEqual(run.call_count, 1)
        self.assertEqual(
            run.call_args.args[1],
            {
                "model_device": "cpu",
                "model_dtype": "float32",
                "model_device_map": None,
                "model_weights": "checkpoint",
            },
        )
        self.assertEqual(overrides, before)

    def test_dict_device_maps_are_single_choices_and_not_mutated(self):
        mapping = {"": "cpu"}
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = self.suite(
                device=["cpu", "cuda:0"], dtype=["float32"], device_map=[mapping]
            )
        self.assertEqual(run.call_count, 1)
        self.assertEqual(report["cases"][0]["runtime"]["device_map"], mapping)
        self.assertEqual(mapping, {"": "cpu"})
        self.assertIsNone(run.call_args.args[1]["model_device"])

    def test_duplicate_choices_do_not_repeat_jobs(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            self.suite(
                device=["cpu", "cpu"],
                dtype=["float32", "float32"],
                device_map=[None, None],
            )
        self.assertEqual(run.call_count, 1)

    def test_bad_axes_fail_before_allocating_models(self):
        for kwargs in (
            {"device": []},
            {"dtype": []},
            {"device_map": []},
            {"dtype": [["float32"]]},
            {
                "load_options": {
                    "candidate": {"dtype": "float32", "model_dtype": "float16"}
                }
            },
        ):
            with (
                self.subTest(kwargs=kwargs),
                patch.object(orchestrator, "_isolated") as run,
            ):
                with self.assertRaises(ValueError):
                    self.suite(**kwargs)
                run.assert_not_called()

    def test_borrowed_models_reject_runtime_changes(self):
        for kwargs in (
            {"device": "cpu"},
            {"dtype": ["float32"], "preset": None},
            {"device_map": [None], "preset": None},
        ):
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, "already-loaded"),
            ):
                models.benchmark([self.model], **kwargs)
        self.assertIsNotNone(self.model.predict(self.images[0], verbose=False))

    def test_checkpoint_records_each_profile_and_only_retries_failed_profile(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(
                orchestrator,
                "_isolated",
                side_effect=[{"status": "PASS"}, {"status": "TIMEOUT"}],
            ):
                first = self.suite(dtype=["float32", "float16"], save=root)
            with patch.object(
                orchestrator, "_isolated", return_value={"status": "PASS"}
            ) as run:
                resumed = self.suite(
                    dtype=["float32", "float16"], save=root, resume=True
                )
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[1]["model_dtype"], "float16")
            self.assertEqual(resumed["counts"], {"PASS": 2})
            self.assertEqual(first["cases"][0], resumed["cases"][0])
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.suite(dtype=["float32", "float64"], save=root, resume=True)

    def test_profile_save_directories_are_distinct(self):
        with tempfile.TemporaryDirectory() as root:
            with (
                patch(
                    "klygo.models._benchmark_data.worker_data",
                    return_value=(self.images, None, None),
                ),
                patch.object(
                    orchestrator, "_isolated", return_value={"status": "PASS"}
                ) as run,
            ):
                self.suite(preset="representative", dtype=["float32", "float16"], save=root)
            folders = [str(call.args[2]["save"]) for call in run.call_args_list]
            self.assertEqual(len(set(folders)), 2)

    def test_unsupported_device_map_is_reported_before_load(self):
        from types import SimpleNamespace

        wrapper = SimpleNamespace(_supports_device_map=False)
        with patch("klygo.models.load._resolve_class", return_value=wrapper):
            with patch("klygo.models.load") as load:
                result = orchestrator._run(
                    "ultralytics/yolov8n", {"model": {"device_map": "auto"}}, {}, False
                )
        self.assertEqual(result["status"], "UNSUPPORTED")
        load.assert_not_called()

    def test_supported_maps_reach_loader_and_report_unsupported_native_mapping(self):
        from types import SimpleNamespace

        parameters = {
            "model_device": None,
            "model_dtype": "float16",
            "model_device_map": "auto",
        }
        wrapper = SimpleNamespace(_supports_device_map=True)
        with patch("klygo.models.load._resolve_class", return_value=wrapper):
            with patch("klygo.models.load", return_value=self.model) as load:
                with patch.object(
                    self.model, "benchmark", return_value={"passed": True}
                ):
                    result = orchestrator._run(
                        "huggingface/grounding-dino-tiny", parameters, {}, False
                    )
            self.assertEqual(result["status"], "PASS")
            load.assert_called_once_with(
                "huggingface/grounding-dino-tiny", **parameters
            )
            with patch(
                "klygo.models.load",
                side_effect=ValueError("Native model does not support device_map"),
            ):
                result = orchestrator._run(
                    "huggingface/grounding-dino-tiny", parameters, {}, False
                )
            self.assertEqual(result["status"], "UNSUPPORTED")

    def test_real_cpu_runtime_profiles_load_fresh_models_and_preserve_dtype(self):
        metadata = self.model._metadata.to_dict()
        metadata["class"] = "test.models.test_benchmark_profiles.RuntimeDetector"
        metadata["details"] = {
            "name": "Runtime fixture",
            "task": "Object-Detection",
            "backend": "PyTorch",
            "library": "torch",
        }
        metadata["model"] = {"device": None, "dtype": None, "device_map": None}
        metadata["flags"]["model"] = True
        with tempfile.TemporaryDirectory() as root:
            config = files.path(root) / "runtime.json"
            files.save(config, metadata, verbose=False)
            report = models.benchmark(
                str(config),
                preset=None,
                source=self.images[:1],
                device=["cpu"],
                dtype=["float32", "float64"],
                iterations=1,
                warmup=0,
                save=files.path(root) / "runs",
                verbose=False,
                timeout=30,
            )
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["cases"]), 2)
        self.assertEqual(
            len({row["report"]["worker_pid"] for row in report["cases"]}), 2
        )
        for row in report["cases"]:
            self.assertEqual(
                row["report"]["parameter_dtype"], "torch." + row["runtime"]["dtype"]
            )
            self.assertEqual(
                row["report"]["load_options"]["dtype"], row["runtime"]["dtype"]
            )
            self.assertEqual(row["report"]["runtime_backend"], "torch")


class TestInstanceRuntimeProfiles(unittest.TestCase):
    setUp = fixtures.TestBenchmark.setUp

    def test_instance_delegates_effective_metadata_and_prompt_without_mutation(self):
        self.model.predict(
            self.images[0], prompt=["person"], threshold=0.7, verbose=False
        )
        before = deepcopy(self.model._metadata.to_dict()), deepcopy(
            self.model.predict_config
        )
        with patch(
            "klygo.models.benchmark.benchmark", return_value={"passed": True}
        ) as run:
            report = self.model.benchmark(
                self.images,
                preset=None,
                device=["cpu"],
                dtype=["float32", "float16"],
                device_map=[None],
                timeout=30,
                verbose=False,
            )
        self.assertTrue(report["passed"])
        metadata = run.call_args.args[0]
        self.assertEqual(metadata["class"], self.model.class_name)
        self.assertEqual(metadata["post"]["threshold"], 0.7)
        self.assertEqual(run.call_args.kwargs["prompt"], ["person"])
        self.assertEqual(run.call_args.kwargs["dtype"], ["float32", "float16"])
        self.assertEqual(
            before, (self.model._metadata.to_dict(), self.model.predict_config)
        )

    def test_mapping_metadata_has_stable_resume_identity(self):
        spec = self.model._metadata.to_dict()
        spec["class"] = self.model.class_name
        with tempfile.TemporaryDirectory() as root:
            options = dict(
                source=self.images,
                preset=None,
                dtype=["float32", "float64"],
                save=root,
                verbose=False,
            )
            with patch.object(
                orchestrator, "_isolated", return_value={"status": "PASS"}
            ) as run:
                models.benchmark(spec, **options)
                models.benchmark(deepcopy(spec), resume=True, **options)
            self.assertEqual(run.call_count, 2)
            changed = deepcopy(spec)
            changed["post"]["threshold"] = 0.8
            with self.assertRaisesRegex(ValueError, "manifest"):
                models.benchmark(changed, resume=True, **options)

    def test_empty_axes_and_unreloadable_classes_fail_before_worker(self):
        with patch.object(orchestrator, "_isolated") as run:
            with self.assertRaisesRegex(ValueError, "empty"):
                self.model.benchmark(
                    self.images,
                    preset=None,
                    dtype=[],
                )
            plain = models.Detector()
            with self.assertRaisesRegex(ValueError, "reloadable"):
                plain.benchmark(dtype=["float32"])
            run.assert_not_called()

    def test_actual_instance_sweep_preserves_weights_dtype_and_prediction_state(self):
        import torch

        metadata = self.model._metadata.to_dict()
        metadata["model"] = {"device": "cpu", "dtype": "float32", "device_map": None}
        model = RuntimeDetector(metadata=metadata)
        model.predict(self.images[0], threshold=0.7, verbose=False)
        with torch.no_grad():
            model.model.weight.fill_(17)
        weights = deepcopy(model.model.state_dict())
        parameter = next(model.model.parameters())
        before = deepcopy(model.predict_config)
        calls = model.calls
        with tempfile.TemporaryDirectory() as root:
            report = model.benchmark(
                self.images[:1],
                device=["cpu"],
                dtype=["float32", "float64"],
                iterations=1,
                warmup=0,
                save=root,
                timeout=30,
                verbose=False,
            )
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["cases"]), 2)
        self.assertIs(next(model.model.parameters()), parameter)
        self.assertEqual(parameter.dtype, torch.float32)
        self.assertEqual(model.predict_config, before)
        self.assertEqual(model.calls, calls)
        for key, value in weights.items():
            torch.testing.assert_close(
                value, model.model.state_dict()[key], rtol=0, atol=0
            )
        for row in report["cases"]:
            self.assertEqual(
                row["report"]["parameter_dtype"], "torch." + row["runtime"]["dtype"]
            )
        self.assertIsNotNone(model.predict(self.images[0], verbose=False))

    def test_instance_compatibility_and_resume_reload_only_once(self):
        with tempfile.TemporaryDirectory() as root:
            options = dict(
                source=self.images,
                preset="compatibility",
                video_source=self.video,
                modules=["modes"],
                dtype="float32",
                save=root,
                verbose=False,
                timeout=30,
            )
            first = self.model.benchmark(**options)
            self.assertTrue(first["passed"], first)
            with patch.object(orchestrator, "_isolated") as run:
                resumed = self.model.benchmark(resume=True, **options)
                run.assert_not_called()
            self.assertEqual(first["cases"], resumed["cases"])
            self.assertEqual(first["cases"][0]["report"]["counts"]["EXPECTED_ERROR"], 10)
