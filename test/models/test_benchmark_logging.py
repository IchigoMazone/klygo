"""Live display, bounded backend output and progress before worker completion."""

from contextlib import redirect_stdout
import io
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from klygo import files, models
from klygo.models._benchmark import _Store
from klygo.models._benchmark_logging import _Progress, _capture, _event_sink
from test.models import test_benchmark as fixtures

orchestrator = fixtures.orchestrator


class TestProgress(unittest.TestCase):
    def test_more_than_5000_lines_update_one_notebook_display(self):
        handle = Mock()
        with (
            patch("IPython.get_ipython", return_value=object()),
            patch("IPython.display.DisplayHandle", return_value=handle),
        ):
            progress = _Progress(True)
            try:
                for i in range(6001):
                    progress.update(f"backend line {i} <unsafe>")
                self.assertEqual(len(progress.lines), 25)
            finally:
                progress.close()
        handle.display.assert_called_once()
        self.assertLessEqual(handle.update.call_count, 4)
        rendered = handle.update.call_args.args[0].data
        self.assertIn("backend line 6000 <unsafe>", rendered)
        self.assertNotIn("backend line 0 ", rendered)

    def test_heartbeat_occurs_before_case_finishes(self):
        handle = Mock()
        tick = threading.Event()
        handle.update.side_effect = lambda value: tick.set()
        with (
            patch("IPython.get_ipython", return_value=object()),
            patch("IPython.display.DisplayHandle", return_value=handle),
        ):
            progress = _Progress(True, log_interval=0.05)
            try:
                progress.update("RUNNING long case")
                tick.clear()
                progress.update("RUNNING next case")
                self.assertTrue(
                    tick.wait(2.5), "No timed refresh while the case was running"
                )
            finally:
                progress.close()

    def test_terminal_does_not_append_per_event_and_quiet_is_silent(self):
        output = io.StringIO()
        with redirect_stdout(output), patch("IPython.get_ipython", return_value=None):
            progress = _Progress(True)
            for i in range(6001):
                progress.update(f"event {i}")
            progress.close()
            self.assertLessEqual(output.getvalue().count("\n"), 3)
            output.seek(0)
            output.truncate()
            quiet = _Progress(False)
            quiet.update("invisible")
            quiet.close()
        self.assertEqual(output.getvalue(), "")

    def test_worker_sink_receives_events_with_local_display_disabled(self):
        messages = []
        with _event_sink(messages.append):
            progress = _Progress(False)
            with _capture(progress):
                print("backend output")
                print("last fragment", end="")
            progress.update("PASS case")
            progress.close()
        self.assertEqual(messages, ["backend output", "last fragment", "PASS case"])

    def test_large_backend_write_stays_bounded(self):
        with (
            patch("IPython.get_ipython", return_value=None),
            redirect_stdout(io.StringIO()),
        ):
            progress = _Progress(True)
            try:
                with _capture(progress):
                    print("x" * 200000, end="")
                self.assertLessEqual(len(progress.lines), 25)
                self.assertTrue(all(len(line) <= 2048 for line in progress.lines))
            finally:
                progress.close()

    def test_disk_log_only_marks_completed_runs(self):
        with tempfile.TemporaryDirectory() as root:
            store = _Store(root, {}, False, False)
            store.case("sample", lambda: print("private backend output"))
            store.report["complete"] = True
            store.close()
            log = files.load(files.path(root) / "completion.log", verbose=False)
            self.assertEqual(len(log.splitlines()), 1)
            self.assertIn("COMPLETED", log)
            self.assertNotIn("private backend output", log)
            self.assertFalse(files.exists(files.path(root) / "events.log"))
            self.assertFalse(files.exists(files.path(root) / "worker.log"))
        with tempfile.TemporaryDirectory() as root:
            store = _Store(root, {}, False, False)
            store.close()
            self.assertFalse(files.exists(files.path(root) / "completion.log"))


class TestWorkerProgress(unittest.TestCase):
    setUp = fixtures.TestBenchmark.setUp

    # Reuse media fixtures, not the parent's test methods.
    def test_worker_emits_case_before_final_result(self):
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
            events = []
            progress = Mock()
            progress.update.side_effect = lambda text: events.append(
                (time.monotonic(), text)
            )
            report = orchestrator._isolated(
                str(config),
                {},
                {
                    "source": self.images,
                    "video_source": self.video,
                    "preset": "compatibility",
                    "modules": ["modes"],
                    "verbose": False,
                },
                False,
                30,
                progress,
            )
            finished = time.monotonic()
            self.assertEqual(report["status"], "PASS", report)
            self.assertTrue(any("LOADING" in text for _, text in events), events)
            self.assertTrue(any("RUNNING modes/" in text for _, text in events), events)
            self.assertTrue(any("PASS" in text for _, text in events), events)
            self.assertTrue(all(timestamp < finished for timestamp, _ in events))

    def test_borrowed_model_is_not_closed_or_reconfigured(self):
        with patch("gc.collect"), patch("klygo.models.load", return_value=self.model):
            result = models.benchmark(
                [self.model],
                source=self.images,
                video_source=self.video,
                modules=["modes"],
                verbose=False,
            )
        self.assertTrue(result["passed"])
        self.assertIsNotNone(self.model.predict(self.images[0], verbose=False))

    def test_real_inputs_are_required(self):
        with self.assertRaisesRegex(ValueError, "supplied real images"):
            self.model.benchmark(preset="compatibility", verbose=False)
        with self.assertRaisesRegex(ValueError, "real video"):
            self.model.benchmark(self.images, preset="compatibility", verbose=False)

    def test_capture_stream_does_not_expose_progress_hook(self):
        import sys
        from klygo.models._benchmark_logging import _Progress, _capture

        with _capture(_Progress(False)):
            self.assertIsNone(getattr(sys.stdout, "progress", None))
            self.assertIsNone(getattr(sys.stderr, "progress", None))

    def test_progress_adds_timestamps_pins_scroll_and_coalesces_cr(self):
        import re

        handle = Mock()
        with (
            patch("IPython.get_ipython", return_value=object()),
            patch("IPython.display.DisplayHandle", return_value=handle),
        ):
            progress = _Progress(True)
            try:
                with _capture(progress):
                    print("10%\r20%\r30%")
            finally:
                progress.close()
        self.assertEqual(len(progress.lines), 1)
        self.assertRegex(progress.lines[0], r"^\[\d{2}:\d{2}:\d{2}\]\s+INFO\s+-\s+30%$")
        rendered = handle.update.call_args.args[0].data
        self.assertNotIn("<div", rendered)
        self.assertIn("Elapsed:", rendered)
        self.assertIn("30%", rendered)

    def test_store_save_logs_writes_benchmark_log_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as root:
            store = _Store(root, {}, False, False, save_logs=True)
            store.progress.update("RUNNING custom/step")
            store.close()
            log_path = files.path(root) / "benchmark.log"
            self.assertTrue(files.exists(log_path))
            content = files.load(log_path, verbose=False)
            self.assertRegex(
                content.strip(), r"^\[\d{2}:\d{2}:\d{2}\]\s+RUN\s+-\s+custom/step$"
            )

    def test_download_and_progress_bars_replace_in_place_and_flush_final(self):
        with tempfile.TemporaryDirectory() as root:
            store = _Store(root, {}, False, False, save_logs=True, log_timezone=7)
            store.progress.update("[1/2] LOADING ultralytics/yolov8n seed=42 {'device': 'cuda:0', 'dtype': 'float32'}")
            store.progress.update("[1/2] LOADING ultralytics/yolov8n")
            store.progress.update("[2/2] LOADING ultralytics/yolo11n seed=42 {'device': None, 'dtype': None}")
            store.progress.update("Downloading https://example.com/yolov8n.pt: 16% ━ 1/6MB")
            store.progress.update("Downloading https://example.com/yolov8n.pt: 100% ━ 6/6MB")
            store.progress.update("RUNNING outputs/video_32")
            store.progress.update("PROGRESS 8/32 frames")
            store.progress.update("PROGRESS 32/32 frames")
            store.progress.update("PASS (5.28s) outputs/video_32")
            store.progress.update("WARNING:sample: flash_attn missing")
            store.progress.update("[1/2] COMPLETED {'PASS': 1, 'FAIL': 0}")
            store.progress.update("[1/2] PASS state/latency_isolation (0.04s)")
            store.progress.update("[1/2] PASS ultralytics/yolov8n seed=42 {'device': 'cuda:0'}")
            store.progress.update("COMPLETED {'PASS': 1, 'FAIL': 0}")
            store.progress.update("SUM Total=1 PASS=1")
            store.close()
            lines = files.load(files.path(root) / "benchmark.log", verbose=False).splitlines()
            dl_lines = [l for l in lines if " DL " in l]
            prog_lines = [l for l in lines if " PROG " in l]
            self.assertEqual(len(dl_lines), 1)
            self.assertIn("100%", dl_lines[0])
            self.assertEqual(len(prog_lines), 1)
            self.assertIn("outputs/video_32 - 32/32 frames", prog_lines[0])
            self.assertTrue(any(" JOB " in l and "device='cuda:0'" in l and "seed=42" in l for l in lines))
            self.assertTrue(any(" JOB " in l and "device=None | dtype=None" in l for l in lines))
            self.assertTrue(any(" LOAD " in l and "ultralytics/yolov8n" in l for l in lines))
            self.assertEqual(sum(1 for l in lines if " JOB " in l and "1/2" in l), 1)
            self.assertTrue(any(" WARN " in l for l in lines))
            self.assertTrue(any(" PASS    0.04s  state/latency_isolation" in l for l in lines))
            self.assertTrue(any(" DONE      1/2  ultralytics/yolov8n" in l for l in lines))
            self.assertTrue(any(" DONE        -  PASS=1" in l for l in lines))
            self.assertTrue(any(" COMP        -  PASS=1" in l for l in lines))
            self.assertTrue(any(" SUM " in l and "Total=1" in l for l in lines))

    def test_aligned_counter_and_ansi_free_file_log(self):
        with tempfile.TemporaryDirectory() as root:
            path = files.path(root) / "benchmark.log"
            progress = _Progress(False, log_path=path)
            progress.update("[1/16] RUNNING YOLO-World")
            progress.update(
                "[1/16] \x1b[32mPASS\x1b[0m YOLO-World native=0 stream=1 packed=0"
            )
            progress.close()
            text = files.load(path, verbose=False)
            self.assertNotIn("\x1b", text)
            lines = text.splitlines()
            self.assertEqual(len(lines), 2)
            for line in lines:
                self.assertRegex(line, r"^\[\d{2}:\d{2}:\d{2}\]\s+(RUN|PASS)\s+1/16\s+YOLO-World")
            self.assertEqual(lines[0].index("1/16"), lines[1].index("1/16"))

    def test_log_color_toggle_applies_ansi_only_to_display(self):
        handle_color = Mock()
        handle_plain = Mock()
        with (
            patch("IPython.get_ipython", return_value=object()),
            patch("IPython.display.DisplayHandle", side_effect=[handle_color, handle_plain]),
        ):
            with tempfile.TemporaryDirectory() as root:
                log_path = files.path(root) / "benchmark.log"
                p_color = _Progress(True, log_path=log_path, log_color=True)
                p_color.update("PASS (0.10s) outputs/images_16")
                p_color.update("FAIL (0.10s) prompts/clear - broken")
                p_color.close()
                p_plain = _Progress(True)
                p_plain.update("[1/2] EXPECTED_ERROR modes/n0s1p1")
                p_plain.update("[1/2] UNSUPPORTED device_map/auto")
                p_plain.update("PASS (0.10s) outputs/images_16")
                self.assertEqual(p_plain.job_counts["FAIL"], 0)
                p_plain.close()
                self.assertNotIn("\x1b", files.load(log_path, verbose=False))
        self.assertIn("\x1b[1;31m", handle_color.update.call_args.args[0].data)
        self.assertNotIn("\x1b", handle_plain.update.call_args.args[0].data)
        with self.assertRaises(TypeError):
            _Progress(False, log_color="yes")

    def test_time_column_width_scales_with_timeout(self):
        self.assertEqual(_Progress(False, timeout=5).time_width, 5)
        self.assertEqual(_Progress(False, timeout=10).time_width, 6)
        self.assertEqual(_Progress(False, timeout=300).time_width, 7)
        self.assertEqual(_Progress(False, timeout=1000).time_width, 8)
