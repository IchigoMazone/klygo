"""Configurable live logging, seed combinations and seed-specific resume."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from klygo import models
from klygo.models._benchmark_logging import _Progress
from test.models import test_benchmark as fixtures
from test.models.test_benchmark_profiles import RuntimeDetector

orchestrator = fixtures.orchestrator


class TestBenchmarkOptions(unittest.TestCase):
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
        return models.benchmark("candidate", **call_kwargs)

    def test_seeds_cross_runtime_combinations_and_reach_each_job(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = self.suite(
                device=["cpu", "cuda:0"],
                dtype=["float32", "float16"],
                device_map=[None, "auto"],
                seed=[7, 13],
                max_log_lines=3,
                log_interval=0.25,
            )
        self.assertEqual(run.call_count, 12)
        self.assertEqual(len({row["id"] for row in report["cases"]}), 12)
        self.assertEqual(report["coverage"]["runs"], 12)
        self.assertEqual(report["manifest"]["seeds"], [7, 13])
        for call, row in zip(run.call_args_list, report["cases"]):
            self.assertEqual(call.args[2]["seed"], row["seed"])
            self.assertEqual(call.args[2]["max_log_lines"], 3)
            self.assertEqual(call.args[2]["log_interval"], 0.25)

    def test_duplicate_seeds_do_not_repeat_jobs(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = self.suite(seed=[7, 7, 13, 7])
        self.assertEqual(run.call_count, 2)
        self.assertEqual([row["seed"] for row in report["cases"]], [7, 13])

    def test_seed_resume_retries_only_failed_seed_and_allows_new_display_options(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.object(
                orchestrator,
                "_isolated",
                side_effect=[{"status": "PASS"}, {"status": "FAIL"}],
            ):
                first = self.suite(seed=[7, 13], save=root)
            with patch.object(
                orchestrator, "_isolated", return_value={"status": "PASS"}
            ) as run:
                resumed = self.suite(
                    seed=[7, 13],
                    save=root,
                    resume=True,
                    max_log_lines=5,
                    log_interval=0.1,
                )
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[2]["seed"], 13)
            self.assertEqual(first["cases"][0], resumed["cases"][0])
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.suite(seed=[7, 14], save=root, resume=True)

    def test_invalid_seeds_and_display_options_fail_before_loading(self):
        cases = [
            {"seed": value} for value in ([], True, [True], [-1], [2**32], [1.5], [[7]])
        ]
        cases += [{"max_log_lines": value} for value in (0, -1, True, 1.5)]
        cases += [
            {"log_interval": value}
            for value in (0, -1, True, float("nan"), float("inf"), "1")
        ]
        with patch.object(orchestrator, "_isolated") as run:
            for kwargs in cases:
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises((TypeError, ValueError)):
                        self.suite(**kwargs)
                    with self.assertRaises((TypeError, ValueError)):
                        self.model.benchmark(self.images, verbose=False, **kwargs)
            run.assert_not_called()

    def test_latency_keeps_caller_rng_and_reports_unapplied_seed(self):
        import torch

        original = self.model.forward
        draws = []
        before = random.getstate(), np.random.get_state(), torch.random.get_rng_state()

        def draw():
            return random.random(), float(np.random.rand()), torch.rand(1).item()

        expected = [draw() for _ in range(3)]
        random.setstate(before[0])
        np.random.set_state(before[1])
        torch.random.set_rng_state(before[2])

        def forward(*args, **kwargs):
            draws.append(draw())
            return original(*args, **kwargs)

        try:
            with patch.object(self.model, "forward", side_effect=forward):
                for seed in (7, 7, 13):
                    report = self.model.benchmark(
                        self.images[:1],
                        seed=seed,
                        iterations=1,
                        warmup=0,
                        verbose=False,
                    )
                    self.assertFalse(report["seed_applied"])
                    self.assertEqual(report["seed_scope"], "caller_rng")
            self.assertEqual(draws, expected)
        finally:
            random.setstate(before[0])
            np.random.set_state(before[1])
            torch.random.set_rng_state(before[2])

    def test_instance_seed_list_delegates_without_runtime_overrides(self):
        with patch(
            "klygo.models.benchmark.benchmark", return_value={"cases": []}
        ) as run:
            self.model.benchmark(
                self.images, seed=[7, 13], max_log_lines=3, log_interval=0.25
            )
        self.assertEqual(run.call_args.kwargs["seed"], [7, 13])
        self.assertEqual(run.call_args.kwargs["max_log_lines"], 3)
        self.assertEqual(run.call_args.kwargs["log_interval"], 0.25)
        self.assertIsNone(run.call_args.kwargs["device"])

    def test_real_seed_workers_have_different_initial_weights_and_keep_original(self):
        import torch

        metadata = self.model._metadata.to_dict()
        metadata["model"] = {"device": "cpu", "dtype": "float32", "device_map": None}
        model = RuntimeDetector(metadata=metadata)
        weights = deepcopy(model.model.state_dict())
        state = torch.random.get_rng_state()
        report = model.benchmark(
            self.images,
            preset=None,
            iterations=1,
            warmup=0,
            seed=[7, 13],
            verbose=False,
            max_log_lines=3,
            log_interval=0.05,
            timeout=30,
        )
        self.assertTrue(report["passed"], report)
        self.assertEqual([row["seed"] for row in report["cases"]], [7, 13])
        self.assertEqual(
            len({row["report"]["worker_pid"] for row in report["cases"]}), 2
        )
        self.assertEqual(
            len({tuple(row["report"]["weights_sha256"]) for row in report["cases"]}),
            2,
        )
        for key, value in weights.items():
            torch.testing.assert_close(
                model.model.state_dict()[key], value, rtol=0, atol=0
            )
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_borrowed_model_seed_list_reuses_current_model_safely(self):
        before = deepcopy(self.model.predict_config)
        report = models.benchmark(
            [self.model],
            preset=None,
            source=self.images[:1],
            seed=[7, 13],
            iterations=1,
            warmup=0,
            verbose=False,
        )
        self.assertTrue(report["passed"], report)
        self.assertEqual([row["seed"] for row in report["cases"]], [7, 13])
        self.assertEqual(self.model.predict_config, before)
        self.assertIsNotNone(self.model.predict(self.images[0], verbose=False))

    def test_custom_max_lines_bounds_one_display(self):
        handle = Mock()
        with (
            patch("IPython.get_ipython", return_value=object()),
            patch("IPython.display.DisplayHandle", return_value=handle),
        ):
            with _Progress(True, max_log_lines=3, log_interval=0.25) as progress:
                for index in range(6001):
                    progress.update(f"custom line {index}")
                self.assertEqual(len(progress.lines), 3)
        handle.display.assert_called_once()
        rendered = handle.update.call_args.args[0].data
        self.assertIn("custom line 6000", rendered)
        self.assertNotIn("custom line 5997", rendered)

    def test_heartbeat_waits_for_configured_interval(self):
        progress = _Progress(False, max_log_lines=3, log_interval=0.25)
        progress.stop.wait = Mock(side_effect=[False, True])
        progress._render = Mock()
        progress._heartbeat()
        self.assertEqual(
            [call.args[0] for call in progress.stop.wait.call_args_list], [0.25, 0.25]
        )
        progress._render.assert_called_once()
        progress.close()

    def test_latency_prints_live_progress_with_configured_settings(self):
        output = io.StringIO()
        with redirect_stdout(output), patch("IPython.get_ipython", return_value=None):
            self.model.benchmark(
                self.images[:1],
                iterations=1,
                warmup=0,
                max_log_lines=3,
                log_interval=0.05,
            )
        self.assertRegex(output.getvalue(), r"COMP\s+-\s+latency")
        self.assertLessEqual(output.getvalue().count("\n"), 4)

    def test_one_line_window_still_throttles_display_updates(self):
        handle = Mock()
        with (
            patch("IPython.get_ipython", return_value=object()),
            patch("IPython.display.DisplayHandle", return_value=handle),
        ):
            with _Progress(True, max_log_lines=1, log_interval=60) as progress:
                for index in range(6001):
                    progress.update(f"one line {index}")
        self.assertEqual(handle.update.call_count, 2)
        self.assertTrue(progress.lines[-1].endswith("one line 6000"))

    def test_compatibility_state_measurement_uses_selected_seed(self):
        original = self.model.benchmark
        with patch.object(self.model, "benchmark", wraps=original) as measured:
            report = original(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["state"],
                seed=13,
                verbose=False,
            )
        self.assertTrue(report["passed"], report)
        measured.assert_called_once()
        self.assertEqual(measured.call_args.kwargs["seed"], 13)
        self.assertFalse(measured.call_args.kwargs["verbose"])
