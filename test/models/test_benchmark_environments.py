"""Subprocess, environment leases and resume for the public benchmark runner."""

import importlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
import venv

from PIL import Image

from klygo import environments, files, models
from klygo.environments._locking import active_leases
from klygo.models import _benchmark_subprocess as worker
from klygo.models._benchmark_logging import _Progress
from test.models.test_benchmark import BenchmarkDetector

orchestrator = importlib.import_module("klygo.models.benchmark")


class ExternalDetector(BenchmarkDetector):
    def forward(self, images, prompt=None, native=False, **kwargs):
        print(f"external interpreter {sys.executable}; marker {os.environ.get('KLYGO_TEST_JOB')}")
        return super().forward(images, prompt=prompt, native=native, **kwargs)


class TestExternalBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(prefix="klygo env ")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = files.path(temporary.name)
        source_root = str(files.path(__file__).resolve().parents[2])
        cls.targets = []
        for name in ("first", "second", "third"):
            prefix = cls.root / f"{name} français"
            builder = venv.EnvBuilder(system_site_packages=True, with_pip=False)
            builder.create(str(prefix))
            target = environments.register(name, prefix, root=cls.root / "registry")
            target.set("KLYGO_TEST_JOB", name)
            site = prefix / ("Lib/site-packages" if os.name == "nt" else
                             f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
            (site / "benchmark_checkout.pth").write_text(
                f"import sys; sys.path.insert(0, {source_root!r})\n", encoding="utf-8"
            )
            cls.targets.append(target)
        cls.source = cls.root / "image français.png"
        Image.new("RGB", (16, 16)).save(cls.source)

    def setUp(self):
        registry = patch.dict(os.environ, {"KLYGO_HOME": str(self.root / "registry")})
        registry.start()
        self.addCleanup(registry.stop)

    def metadata(self, profile=None):
        metadata = ExternalDetector()._metadata.to_dict()
        metadata.update(
            {"class": f"{__name__}.ExternalDetector", "environment_profile": profile,
             "details": {"name": "External Fixture", "task": "Object-Detection",
                         "backend": "Custom", "library": "test"}}
        )
        return metadata

    def test_exact_interpreter_activation_lease_and_resume(self):
        first, second = self.targets[:2]
        target = environments.register("resume-profile", first.path, root=self.root / "registry")
        target.set("KLYGO_TEST_JOB", "first")
        metadata = self.metadata(target.name)
        run = self.root / "run français"
        locks = target._lock_path().parent
        actual_run = orchestrator._run_external

        def assert_leased(*args, **kwargs):
            self.assertTrue(active_leases(locks, target.name))
            return actual_run(*args, **kwargs)

        kwargs = dict(
            source=self.source, preset=None, iterations=1, warmup=0,
            seed=17, timeout=60, verbose=False, save=run,
        )
        with patch.object(orchestrator, "_run_external", side_effect=assert_leased):
            report = models.benchmark(metadata, **kwargs)
        self.assertEqual(report["counts"], {"PASS": 1}, report["cases"])
        self.assertFalse(active_leases(locks, target.name))
        self.assertEqual(
            report["manifest"]["target_environments"][target.name]["python_executable"],
            str(first.python),
        )
        self.assertEqual(report["cases"][0]["seed"], 17)
        self.assertIn(
            f"external interpreter {first.python}; marker first",
            files.load(run / "benchmark.log", verbose=False),
        )
        with patch.object(orchestrator, "_run_external") as rerun:
            resumed = models.benchmark(metadata, resume=True, **kwargs)
            rerun.assert_not_called()
        self.assertEqual(resumed["cases"], report["cases"])
        environments.register(target.name, second.path, root=self.root / "registry")
        with self.assertRaisesRegex(ValueError, "manifest"):
            models.benchmark(metadata, resume=True, **kwargs)
        kwargs["save"] = self.root / "second-run"
        report = models.benchmark(metadata, save_logs=False, **kwargs)
        self.assertEqual(report["counts"], {"PASS": 1}, report["cases"])
        self.assertEqual(
            report["manifest"]["target_environments"][target.name]["python_executable"],
            str(second.python),
        )
        self.assertFalse(files.exists(kwargs["save"] / "benchmark.log"))

    def test_selects_multiple_profiles_and_falls_back_to_local(self):
        first, second = self.targets[:2]
        entries = [
            {**self.metadata(profile), "model_id": f"model-{profile}"}
            for profile in (first.name, second.name, "unregistered")
        ]
        options = dict(
            source=self.source, preset=None, iterations=1, warmup=0,
            timeout=60, verbose=False, save=self.root / "automatic",
        )
        actual_run = orchestrator._run_external
        locks = first._lock_path().parent

        def assert_only_job_is_leased(python, *args, **kwargs):
            self.assertEqual(bool(active_leases(locks, first.name)), python == first.python)
            self.assertEqual(bool(active_leases(locks, second.name)), python == second.python)
            return actual_run(python, *args, **kwargs)

        def assert_local_is_not_leased(*args, **kwargs):
            self.assertFalse(active_leases(locks, first.name))
            self.assertFalse(active_leases(locks, second.name))
            return {"status": "PASS"}

        with (
            patch.object(orchestrator, "_run_external", side_effect=assert_only_job_is_leased),
            patch.object(orchestrator, "_isolated", side_effect=assert_local_is_not_leased) as local,
        ):
            report = models.benchmark(entries, **options)
            local.assert_called_once()
            self.assertEqual(local.call_args.args[0]["model_id"], "model-unregistered")
        self.assertEqual(report["counts"], {"PASS": 3}, report["cases"])
        self.assertEqual(
            [job["target_environment"] for job in report["manifest"]["jobs"]],
            [first.name, second.name, None],
        )
        log = files.load(options["save"] / "benchmark.log", verbose=False)
        for target in (first, second):
            actual = report["manifest"]["target_environments"][target.name]
            self.assertEqual(actual["python_executable"], str(target.python))
            self.assertIn(f"external interpreter {target.python}; marker {target.name}", log)
        with patch.object(orchestrator, "_run_external") as rerun:
            self.assertEqual(models.benchmark(entries, resume=True, **options)["cases"], report["cases"])
            rerun.assert_not_called()

    def test_three_profiles_use_three_registered_interpreters(self):
        entries = [
            {**self.metadata(target.name), "model_id": f"model-{target.name}"}
            for target in self.targets
        ]
        run = self.root / "three-profiles"
        report = models.benchmark(
            entries, source=self.source, preset=None, iterations=1, warmup=0,
            timeout=60, verbose=False, save=run,
        )
        self.assertEqual(report["counts"], {"PASS": 3}, report["cases"])
        log = files.load(run / "benchmark.log", verbose=False)
        locks = self.targets[0]._lock_path().parent
        for target in self.targets:
            recorded = report["manifest"]["target_environments"][target.name]
            self.assertEqual(recorded["python_executable"], str(target.python))
            self.assertIn(f"external interpreter {target.python}; marker {target.name}", log)
            self.assertFalse(active_leases(locks, target.name))

    def test_unavailable_profile_does_not_stop_other_models(self):
        first, second = self.targets[:2]
        entries = [
            {**self.metadata(target.name), "model_id": f"model-{target.name}"}
            for target in (first, second)
        ]
        locks = first._lock_path().parent

        def assert_failed_target_released(python, *args, **kwargs):
            self.assertFalse(active_leases(locks, first.name))
            self.assertTrue(active_leases(locks, second.name))
            return {"status": "FAIL", "reason": "Executable failed to start"}

        with (
            patch.object(
                orchestrator, "_probe",
                side_effect=[ValueError("target startup failed"), {"name": second.name}, {"name": second.name}],
            ),
            patch.object(orchestrator, "_run_external", side_effect=assert_failed_target_released) as run,
        ):
            report = models.benchmark(entries, source=self.source, preset=None, verbose=False)
        self.assertEqual(report["counts"], {"SKIPPED_ENVIRONMENT": 1, "FAIL": 1})
        self.assertEqual(report["cases"][0]["reason"], "target startup failed")
        self.assertEqual(run.call_args.args[0], second.python)
        self.assertFalse(active_leases(locks, second.name))

    def test_job_skips_when_identity_changes_after_preflight(self):
        target = self.targets[0]
        with (
            patch.object(
                orchestrator, "_probe",
                side_effect=[{"fingerprint": "before"}, {"fingerprint": "after"}],
            ) as probe,
            patch.object(orchestrator, "_run_external") as run,
        ):
            report = models.benchmark(
                self.metadata(target.name), source=self.source, preset=None, verbose=False,
            )
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(report["counts"], {"SKIPPED_ENVIRONMENT": 1})
        self.assertIn("changed since benchmark preflight", report["cases"][0]["reason"])
        self.assertFalse(active_leases(target._lock_path().parent, target.name))
        run.assert_not_called()

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "torchvision")),
        "The Torch model profile requires torch and torchvision",
    )
    def test_native_torch_model_loads_in_both_interpreters(self):
        import cv2
        import numpy as np

        video = self.root / "torch-fixture.avi"
        writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"MJPG"), 8, (32, 32)
        )
        self.assertTrue(writer.isOpened())
        try:
            for intensity in range(8):
                writer.write(np.full((32, 32, 3), intensity, dtype=np.uint8))
        finally:
            writer.release()
        name = "torch/tiny-yolov2-voc"
        for target in self.targets[:2]:
            with self.subTest(environment=target.name):
                environments.register("torch", target.path, root=self.root / "registry")
                report = models.benchmark(
                    name, source=[self.source, self.source], video_source=video,
                    modules=["loading"], device="cpu",
                    load_options={name: {"model_image_size": 32}},
                    verbose=False, timeout=60,
                )
                self.assertEqual(report["counts"], {"PASS": 1}, report["cases"])
                self.assertEqual(report["cases"][0]["effective_runtime"]["device"], "cpu")

    def test_rejects_env_keywords_and_unsupported_external_inputs(self):
        target = self.targets[0]
        entry = self.metadata(target.name)
        options = dict(source=self.source, preset=None, verbose=False)
        for override in ("local", target, None):
            with self.subTest(override=override), self.assertRaisesRegex(TypeError, "does not accept env"):
                models.benchmark(entry, env=override, **options)
        with self.assertRaisesRegex(TypeError, "load_options do not accept env"):
            models.benchmark(entry, load_options={entry["model_id"]: {"env": "local"}}, **options)
        with self.assertRaisesRegex(TypeError, "JSON-compatible"):
            models.benchmark(entry, transform=lambda x: x, **options)
        with patch.object(worker, "_WORKER", "nonexistent_klygo_worker"):
            report = models.benchmark(entry, **options)
        self.assertEqual(report["counts"], {"SKIPPED_ENVIRONMENT": 1})
        self.assertIn("Install a compatible Klygo", report["cases"][0]["reason"])
        self.assertFalse(active_leases(target._lock_path().parent, target.name))

    def test_loaded_models_are_rejected_without_registry_lookup(self):
        model = models.load(self.metadata())
        with patch.object(environments, "get") as get:
            for value in (model, [model], ["candidate", model]):
                with self.assertRaisesRegex(TypeError, r"Use model\.benchmark\(\)"):
                    models.benchmark(value)
        get.assert_not_called()

    def test_incompatible_profile_and_timeout_release_lease(self):
        target = self.targets[0]
        environments.register("locate-anything", target.path, root=self.root / "registry")
        options = dict(source=self.source, preset=None, verbose=False)
        report = models.benchmark(self.metadata("locate-anything"), **options)
        self.assertEqual(report["counts"], {"SKIPPED_ENVIRONMENT": 1}, report["cases"])
        report = models.benchmark(self.metadata(target.name), timeout=0.05, **options)
        self.assertEqual(report["counts"], {"TIMEOUT": 1}, report["cases"])
        self.assertFalse(active_leases(target._lock_path().parent, target.name))

    def test_cancelled_run_releases_lease_and_marks_checkpoint(self):
        target = self.targets[0]
        locks = target._lock_path().parent
        save = self.root / "cancelled-run"

        def interrupted(*args, **kwargs):
            self.assertTrue(active_leases(locks, target.name))
            raise KeyboardInterrupt()

        with patch.object(orchestrator, "_run_external", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                models.benchmark(
                    self.metadata(target.name), source=self.source, preset=None,
                    verbose=False, save=save,
                )
        self.assertFalse(active_leases(locks, target.name))
        self.assertEqual(files.load(save / "checkpoint.json", verbose=False)["counts"], {"INTERRUPTED": 1})
        self.assertFalse(files.exists(save / "summary.json"))


class TestExternalTransport(unittest.TestCase):
    def test_concurrent_streams_and_final_partial_lines(self):
        script = (
            "import sys, threading; "
            "a=threading.Thread(target=lambda: sys.stdout.write('x'*250000+'Ðone')); "
            "b=threading.Thread(target=lambda: sys.stderr.write('y'*250000+'Énd')); "
            "a.start(); b.start(); a.join(); b.join()"
        )
        received = {"stdout": [], "stderr": []}
        launch = worker.subprocess.Popen

        def python_command(argv, **kwargs):
            return launch([argv[0], "-X", "utf8", "-c", script], **kwargs)

        with patch.object(worker.subprocess, "Popen", side_effect=python_command):
            result = worker._launch(
                sys.executable, None, [], 20,
                lambda stream, line: received[stream].append(line),
            )
        self.assertEqual(result, 0)
        self.assertEqual("".join(received["stdout"]), "x" * 250000 + "Ðone")
        self.assertEqual("".join(received["stderr"]), "y" * 250000 + "Énd")
        self.assertTrue(all(len(line) <= 2048 for lines in received.values() for line in lines))

    def test_worker_result_validation_and_launch_failure(self):
        for scenario in ("missing", "malformed", "wrong_id", "exit", "launch", "cancel"):
            with (
                self.subTest(scenario=scenario),
                tempfile.TemporaryDirectory() as scratch,
                patch("sys.stdout", io.StringIO()),
                _Progress(False) as progress,
            ):
                root = files.path(scratch)

                def simulate_launch(*args):
                    result = root / "result.json"
                    if scenario == "malformed":
                        result.write_text("{", encoding="utf-8")
                    elif scenario == "wrong_id":
                        files.save(result, {"protocol": 1, "id": "wrong", "outcome": {"status": "PASS"}}, verbose=False)
                    elif scenario == "exit":
                        return 2
                    elif scenario == "launch":
                        raise OSError("launch failed")
                    elif scenario == "cancel":
                        raise KeyboardInterrupt()
                    return 0

                with patch.object(worker, "_launch", side_effect=simulate_launch):
                    if scenario == "cancel":
                        with self.assertRaises(KeyboardInterrupt):
                            worker._run_external(sys.executable, {}, root, {"id": "job"}, 2, progress)
                    else:
                        result = worker._run_external(sys.executable, {}, root, {"id": "job"}, 2, progress)
                        self.assertEqual(result["status"], "FAIL")
