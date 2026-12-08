"""Independent ownership, shared logging/cache coordination and RNG regressions."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import multiprocessing
import random
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import files
from klygo.models._benchmark import _ISOLATED_WORKER, _seeded, _seed_metadata
from klygo.models._benchmark_logging import _capture
from klygo.models._cache import cache_lock
from test.models.test_vocabulary_contract import VocabularyDetector
from klygo.models.detection.hooks import TextPrompt


def cache_process(resource, acquired, release):
    with cache_lock(resource):
        acquired.set()
        if not release.wait(10):
            raise RuntimeError("Timed out waiting for cache test release")


class Sink:
    def __init__(self):
        self.lines = []

    def update(self, text):
        self.lines.append(text)


class TestInstanceOwnership(unittest.TestCase):
    def test_independent_inference_overlaps_without_prompt_or_source_leakage(self):
        for native in (False, True):
            for streaming in (False, True):
                with self.subTest(native=native, stream=streaming):
                    barrier = threading.Barrier(2, timeout=10)

                    def run(label):
                        detector = VocabularyDetector(hook=TextPrompt())
                        original = detector.forward

                        def infer(*args, **kwargs):
                            barrier.wait()
                            return original(*args, **kwargs)

                        detector.forward = infer
                        image = Image.new("RGB", (12, 12), label)
                        output = detector.predict(
                            [image] * 3,
                            prompt=label,
                            native=native,
                            stream=streaming,
                            batch=1,
                            verbose=False,
                        )
                        try:
                            frames = list(output)
                        finally:
                            if streaming:
                                output.close()
                        if native:
                            self.assertEqual(
                                [row["labels"] for batch in frames for row in batch],
                                [[label]] * 3,
                            )
                        else:
                            self.assertEqual(
                                [frame.names for frame in frames], [{0: label}] * 3
                            )
                            self.assertEqual(
                                [frame.image_size for frame in frames], [(12, 12)] * 3
                            )
                        return detector.predict_config["prompt"]

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        tasks = [pool.submit(run, label) for label in ("red", "blue")]
                        self.assertEqual(
                            [task.result(timeout=20) for task in tasks],
                            [["red"], ["blue"]],
                        )

    def test_raw_independent_owners_keep_native_output_and_labels(self):
        barrier = threading.Barrier(2, timeout=10)

        def run(label, size):
            detector = VocabularyDetector(hook=TextPrompt())
            original = detector.forward

            def infer(*args, **kwargs):
                barrier.wait()
                return original(*args, **kwargs)

            detector.forward = infer
            output = detector.predict([Image.new("RGB", size)], prompt=label, raw=True)
            self.assertIsInstance(output, list)
            self.assertEqual(output[0]["labels"], [label])

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [
                pool.submit(run, "dog", (12, 12)),
                pool.submit(run, "cat", (18, 15)),
            ]
            for future in tasks:
                future.result(timeout=20)

    def test_tf_cold_cache_and_independent_saved_model_inference(self):
        import importlib.util

        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("TensorFlow is not installed")
        import tensorflow as tf
        from klygo import models
        from klygo.models.detection.detectors import (
            tensorflow_ssd_mobilenet_v2 as adapter,
        )

        class LocalModel(tf.Module):
            @tf.function(
                input_signature=[
                    tf.TensorSpec((None, None, None, 3), tf.uint8, name="images")
                ]
            )
            def serve(self, images):
                batch = tf.shape(images)[0]
                return {
                    "detection_boxes": tf.tile([[[0.1, 0.2, 0.8, 0.9]]], [batch, 1, 1]),
                    "detection_scores": tf.fill([batch, 1], 0.9),
                    "detection_classes": tf.ones([batch, 1]),
                    "num_detections": tf.ones([batch]),
                }

        with tempfile.TemporaryDirectory() as root:
            source = files.path(root) / "source"
            local = LocalModel()
            tf.saved_model.save(
                local, str(source), signatures={"serving_default": local.serve}
            )
            model_id = "ssd_mobilenet_v2_320x320_coco17_tpu-8"

            def extract(archive, destination, **kwargs):
                files.copy(source, files.path(destination) / model_id / "saved_model")

            barrier = threading.Barrier(2, timeout=20)

            def run(size):
                detector = models.load(
                    "tensorflow/ssd-mobilenet-v2-320-coco",
                    cache_dir=str(files.path(root) / "cache"),
                )
                barrier.wait()
                output = detector.predict(Image.new("RGB", size), verbose=False)
                self.assertEqual(output[0].labels, ["person"])
                w, h = size
                np.testing.assert_allclose(
                    output[0].boxes, [[0.2 * w, 0.1 * h, 0.9 * w, 0.8 * h]], atol=1e-5
                )
                return detector

            with (
                patch.object(adapter.files, "download") as download,
                patch.object(adapter.archive, "extract", side_effect=extract),
            ):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    tasks = [pool.submit(run, size) for size in ((20, 10), (30, 20))]
                    detectors = [future.result(timeout=45) for future in tasks]
                download.assert_called_once()
                self.assertIsNot(detectors[0].model, detectors[1].model)

    def test_close_and_failure_leave_other_instance_and_reuse_intact(self):
        ready, closed = threading.Event(), threading.Event()

        def first():
            detector = VocabularyDetector(hook=TextPrompt())
            stream = detector.predict(
                [Image.new("RGB", (12, 12))] * 3,
                prompt="dog",
                stream=True,
                verbose=False,
            )
            self.assertEqual(next(iter(stream)).names, {0: "dog"})
            ready.set()
            stream.close()
            detector.fail = True
            with self.assertRaisesRegex(RuntimeError, "native fixture failure"):
                detector.predict(
                    Image.new("RGB", (12, 12)), prompt="horse", verbose=False
                )
            detector.fail = False
            self.assertEqual(
                detector.predict(Image.new("RGB", (12, 12)), verbose=False).names,
                {0: "dog"},
            )
            closed.set()

        def second():
            detector = VocabularyDetector(hook=TextPrompt())
            if not ready.wait(10):
                raise RuntimeError("First owner never opened its stream")
            stream = detector.predict(
                [Image.new("RGB", (18, 15))] * 3,
                prompt="cat",
                stream=True,
                verbose=False,
            )
            try:
                self.assertEqual(next(iter(stream)).names, {0: "cat"})
                self.assertTrue(closed.wait(10))
                self.assertEqual([frame.names for frame in stream], [{0: "cat"}] * 2)
            finally:
                stream.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(first), pool.submit(second)]
            for future in futures:
                future.result(timeout=20)

    def test_metadata_hooks_and_results_do_not_alias(self):
        a, b = VocabularyDetector(hook=TextPrompt()), VocabularyDetector(
            hook=TextPrompt()
        )
        self.assertIsNot(a.prompt_hook, b.prompt_hook)
        a.settings["post"]["threshold"] = 0.8
        self.assertEqual(b.metadata["post"]["threshold"], 0.25)
        image = Image.new("RGB", (12, 12))
        result = a.predict(image, prompt="dog", packed=True, verbose=False)
        a.predict(image, prompt="cat", verbose=False)
        self.assertEqual(result.names, {0: "dog"})
        self.assertEqual(b.names, {})

    def test_real_torch_instances_match_sequential_reference(self):
        import torch
        from klygo import models

        torch.set_num_threads(2)
        image = Image.new("RGB", (32, 32), "green")
        reference = models.load("torch/tiny-yolov2-voc", device="cpu", image_size=32)
        state = {
            key: value.clone() for key, value in reference.model.state_dict().items()
        }
        expected = reference.model(torch.zeros(1, 3, 32, 32)).detach()
        barrier = threading.Barrier(2, timeout=20)

        def run():
            detector = models.load("torch/tiny-yolov2-voc", device="cpu", image_size=32)
            detector.model.load_state_dict(state)
            barrier.wait()
            with torch.no_grad():
                actual = detector.model(torch.zeros(1, 3, 32, 32))
            torch.testing.assert_close(actual, expected)
            output = detector.predict(image, verbose=False)
            self.assertEqual(output[0].image_size, (32, 32))
            return {
                key: value.clone() for key, value in detector.model.state_dict().items()
            }

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(run) for _ in range(2)]
            for future in tasks:
                for key, value in future.result(timeout=45).items():
                    torch.testing.assert_close(value, state[key])


class TestSharedResources(unittest.TestCase):
    def test_concurrent_capture_routes_and_restores_out_of_order(self):
        fallback, a, b = io.StringIO(), Sink(), Sink()
        opened, second_opened, first_closed = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        original_out, original_err = sys.stdout, sys.stderr

        def first():
            with _capture(a):
                print("first")
                opened.set()
                self.assertTrue(second_opened.wait(5))
            first_closed.set()

        def second():
            self.assertTrue(opened.wait(5))
            with _capture(b):
                second_opened.set()
                self.assertTrue(first_closed.wait(5))
                print("second", file=sys.stderr)
                print("fragment", end="")

        with redirect_stdout(fallback):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(first), pool.submit(second)]
                self.assertTrue(second_opened.wait(5))
                print("unrelated")
                for future in futures:
                    future.result(timeout=10)
            self.assertIs(sys.stdout, fallback)
        self.assertIs(sys.stdout, original_out)
        self.assertIs(sys.stderr, original_err)
        self.assertEqual(a.lines, ["first"])
        self.assertEqual(b.lines, ["second", "fragment"])
        self.assertEqual(fallback.getvalue(), "unrelated\n")

    def test_nested_capture_failure_restores_parent(self):
        a, b = Sink(), Sink()
        before = sys.stdout, sys.stderr
        with _capture(a):
            print("outer1")
            with self.assertRaises(ValueError), _capture(b):
                print("inner")
                raise ValueError("test")
            print("outer2")
        self.assertEqual(a.lines, ["outer1", "outer2"])
        self.assertEqual(b.lines, ["inner"])
        self.assertEqual((sys.stdout, sys.stderr), before)

    def test_inline_seed_does_not_reset_other_thread_rng(self):
        state = random.getstate(), np.random.get_state()
        try:
            random.seed(123)
            np.random.seed(123)
            expected = random.Random(123).random(), np.random.RandomState(123).rand()
            with _seeded(999):
                with ThreadPoolExecutor(max_workers=1) as pool:
                    actual = pool.submit(
                        lambda: (random.random(), np.random.rand())
                    ).result(timeout=5)
                self.assertFalse(_seed_metadata()["seed_applied"])
            self.assertEqual(actual, expected)
        finally:
            random.setstate(state[0])
            np.random.set_state(state[1])

    def test_worker_scope_applies_seed_and_restores_state(self):
        token = _ISOLATED_WORKER.set(True)
        state = random.getstate()
        try:
            values = []
            for seed in (17, 17, 18):
                with _seeded(seed):
                    values.append(random.random())
                    self.assertTrue(_seed_metadata()["seed_applied"])
            self.assertEqual(values[0], values[1])
            self.assertNotEqual(values[0], values[2])
            self.assertEqual(random.getstate(), state)
        finally:
            _ISOLATED_WORKER.reset(token)

    def test_cache_serializes_same_resource_and_releases_on_failure(self):
        with tempfile.TemporaryDirectory() as root:
            resource = files.path(root) / "data"
            entered, release, waiting = (
                threading.Event(),
                threading.Event(),
                threading.Event(),
            )

            def first():
                with self.assertRaises(ValueError), cache_lock(resource):
                    entered.set()
                    self.assertTrue(release.wait(5))
                    raise ValueError("failed initialization")

            def second():
                waiting.set()
                with cache_lock(resource):
                    return files.exists(resource)

            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(first)
                self.assertTrue(entered.wait(5))
                b = pool.submit(second)
                self.assertTrue(waiting.wait(5))
                self.assertFalse(b.done())
                with cache_lock(files.path(root) / "unrelated"):
                    release.set()
                a.result(timeout=10)
                self.assertFalse(b.result(timeout=10))

    def test_cache_lock_coordinates_spawned_process(self):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as root:
            resource = str(files.path(root) / "data")
            acquired, release = context.Event(), context.Event()
            process = context.Process(
                target=cache_process, args=(resource, acquired, release)
            )
            try:
                with cache_lock(resource):
                    process.start()
                    self.assertFalse(acquired.wait(0.5))
                self.assertTrue(acquired.wait(15))
                release.set()
                process.join(15)
                self.assertFalse(process.is_alive())
                self.assertEqual(process.exitcode, 0)
            finally:
                release.set()
                if process.is_alive():
                    process.terminate()
                    process.join(5)

    def test_coco_cold_publication_is_single_owner(self):
        from klygo.models import _benchmark_data as data

        with tempfile.TemporaryDirectory() as root:
            target = files.path(root) / "coco128"

            def extract(archive, destination, **kwargs):
                staged = files.path(destination) / "coco128"
                files.mkdir(staged / "images/train2017")
                files.mkdir(staged / "labels/train2017")
                time.sleep(0.05)

            with (
                patch.object(data, "_COCO_CACHE", str(target)),
                patch.object(data.files, "download") as download,
                patch.object(data.archive, "extract", side_effect=extract),
                patch.object(data.datasets, "load", return_value=[None] * 128),
            ):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(data._coco128) for _ in range(2)]
                    for future in futures:
                        self.assertEqual(len(future.result(timeout=10)), 128)
                download.assert_called_once()
                self.assertTrue(files.is_file(target / "benchmark_coco128.yaml"))


if __name__ == "__main__":
    unittest.main()
