"""Vocabulary isolation regression tests for closed, open and generated labels."""

from collections.abc import Iterator
from copy import deepcopy
import unittest
import numpy as np
from unittest.mock import patch

from PIL import Image
from klygo import models
from klygo.models.detection.hooks import ClassPrompt, TextPrompt, TaskPrompt
from klygo.models.detection.results import Box, build_detections
from test.models.test_prediction_lifecycle import (
    FakeYOLO,
    _HAS_ULTRALYTICS,
    YOLOWorldDetect,
)


class NativeBoxes:
    data = np.array([[1, 1, 5, 5, 0.9, 0]], dtype=np.float32)
    def __len__(self):
        return 1


class DetectedWorld(FakeYOLO):
    def predict(self, source, stream=False, **kwargs):
        original = super().predict(source, stream=stream, **kwargs)
        def generate():
            for result in original:
                result.boxes = NativeBoxes()
                yield result
        return generate() if stream else list(generate())


class VocabularyDetector(models.Detector):
    def __init__(self, names=None, hook=None, records=None):
        super().__init__(
            {
                "model_id": "vocabulary-fixture",
                "flags": {"post": True},
                "post": {"threshold": 0.25},
                "priority": {"post": ["threshold"]},
            }
        )
        self.names = dict(names or {})
        self.prompt_hook = hook or TaskPrompt()
        self.records = records or [["person", "car"], ["dog", "person"], ["robot"], []]
        self.fail = False

    def forward(self, images, prompt=None, native=False, **kwargs):
        if self.fail:
            raise RuntimeError("native fixture failure")
        if isinstance(self.prompt_hook, ClassPrompt):
            names, ids = self.prompt_hook.prepare(prompt, names=self.names)
            labels = [names[cid] for cid in (list(names) if ids is None else ids)]
        elif isinstance(self.prompt_hook, TextPrompt):
            names, labels = self.prompt_hook.prepare(prompt)
            labels = list(reversed(labels))
        else:
            names = {}
        records = []
        for image in images:
            found = labels if names else self.records[image.getpixel((0, 0))[0]]
            records.append(
                {
                    "boxes": [[1, 1, 5, 5]] * len(found),
                    "scores": [0.9] * len(found),
                    "labels": found,
                }
            )
        return records if native else build_detections(images, records, names=names)


class TestVocabularyContract(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new("RGB", (12, 12), (i, 0, 0)) for i in range(4)]

    def test_closed_sparse_ids_active_names_and_duplicate_prompt(self):
        names = {0: "background", 2: "person", 9: "car"}
        model = VocabularyDetector(names, ClassPrompt())
        for packed in (False, True):
            result = model.predict(
                self.images[:2],
                prompt=["CAR", "person", "car"],
                batch=2,
                packed=packed,
                verbose=False,
            )
            self.assertEqual(result[0].class_ids, [9, 2])
            self.assertEqual(result.names, {9: "car", 2: "person"})
            self.assertEqual(result[0].names, {9: "car", 2: "person"})
            self.assertEqual(model.names, names)
        for prompt in ([1], ["unknown"]):
            with self.assertRaises(ValueError):
                model.predict(self.images[0], prompt=prompt, verbose=False)

    def test_empty_closed_open_results_and_unexpected_native_ids(self):
        for model, prompt, expected in (
            (
                VocabularyDetector({2: "person", 9: "car"}, ClassPrompt()),
                "car",
                {2: "person", 9: "car"},
            ),
            (
                VocabularyDetector(hook=TextPrompt()),
                ["dog", "cat"],
                {0: "dog", 1: "cat"},
            ),
        ):
            with patch.object(
                model, "forward", return_value=[{"boxes": [], "labels": []}]
            ):
                result = model(self.images[0], prompt=prompt, verbose=False)
            self.assertEqual(result.names, {})
            self.assertEqual(result[0].names, {})
            invalid = [
                {"boxes": [[1, 1, 4, 4]], "labels": ["unknown"], "class_ids": [99]}
            ]
            with patch.object(model, "forward", return_value=invalid):
                with self.assertRaisesRegex(
                    ValueError, "outside the effective vocabulary"
                ):
                    model(self.images[0], prompt=prompt, verbose=False)

    def test_open_prompt_order_empty_frame_and_fixed_wrapper_names(self):
        model = VocabularyDetector(hook=TextPrompt())
        result = model.predict(
            self.images[:2], prompt=["person", "car", "person", "dog"], verbose=False
        )
        self.assertEqual(result[0].class_ids, [2, 1, 0])
        self.assertEqual(result.names, {0: "person", 1: "car", 2: "dog"})
        self.assertEqual(model.names, {})

    def test_generated_stream_ids_snapshots_empty_frame_and_independent_calls(self):
        model = VocabularyDetector()
        stream = model.predict(self.images, stream=True, batch=2, verbose=False)
        iterator = iter(stream)
        first = next(iterator)
        self.assertEqual(first.names, {0: "person", 1: "car"})
        second = next(iterator)
        self.assertEqual(second.class_ids, [2, 0])
        self.assertEqual(second.names, {0: "person", 2: "dog"})
        third = next(iterator)
        empty = next(iterator)
        self.assertEqual(third.class_ids, [3])
        self.assertEqual(third.names, {3: "robot"})
        self.assertEqual(empty.names, {})
        first.append(Box([2, 2, 4, 4], label="edited"))
        self.assertNotIn("edited", second.names.values())
        stream.close()
        self.assertEqual(model.names, {})
        separate = model.predict(self.images[2], verbose=False)
        self.assertEqual(separate.names, {0: "robot"})

    def test_generated_batch_and_packed_consistency(self):
        for packed in (False, True):
            model = VocabularyDetector()
            result = model.predict(self.images, batch=2, packed=packed, verbose=False)
            self.assertEqual(
                result.names, {0: "person", 1: "car", 2: "dog", 3: "robot"}
            )
            self.assertEqual(
                [frame.class_ids for frame in result], [[0, 1], [2, 0], [3], []]
            )

    def test_configuration_and_failure_isolation(self):
        model = VocabularyDetector()
        model.predict(self.images[0], prompt="<OD>", threshold=0.5, verbose=False)
        before = deepcopy(model.predict_config)
        model.benchmark(self.images[0], iterations=1, warmup=0, verbose=False)
        self.assertEqual(model.predict_config, before)
        model.fail = True
        with self.assertRaises(RuntimeError):
            model.warmup()
        self.assertEqual(model.predict_config, before)
        copy = model.predict_config
        copy["prompt"] = "changed"
        self.assertEqual(model.predict_config, before)


@unittest.skipUnless(_HAS_ULTRALYTICS, "Ultralytics is not installed")
class TestWorldVocabulary(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (12, 12))
        self.loader_patch = patch(
            "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorld",
            DetectedWorld,
        )
        self.loader_patch.start()
        self.addCleanup(self.loader_patch.stop)
        self.model = self.make_model()

    def make_model(self):
        return models.load("ultralytics/yolov8s-worldv2")

    def test_transitions_and_default_reset(self):
        m = self.model
        m(self.image, verbose=False)
        self.assertEqual(m.model.changes, [])
        for prompt in (["dog", "cat"], None):
            if prompt is not None:
                m(self.image, prompt=prompt, verbose=False)
                m(self.image, verbose=False)
                m(self.image, prompt=prompt, verbose=False)
                self.assertEqual(m.model.changes, [["dog", "cat"]])
            else:
                m(self.image, prompt=None, verbose=False)
                self.assertEqual(m.model.names, {0: "person", 1: "car"})
        self.assertEqual(m.names, {})
        self.assertNotIn("default_classes", m.predict_config)

    def test_exclusive_32_frames_sets_once_and_does_not_hold_lock_at_yield(self):
        m = self.model
        result = m([self.image] * 32, prompt=["dog", "cat"], stream=True, verbose=False)
        count = 0
        for frame in result:
            self.assertEqual(frame.names, {0: "dog"})
            count += 1
        self.assertEqual(count, 32)
        self.assertEqual(m.model.changes, [["dog", "cat"]])
        self.assertEqual(m.names, {})

    def test_independent_streams_close_and_failure(self):
        m = self.model
        a = m([self.image] * 3, prompt="dog", stream=True, verbose=False)
        other = self.make_model()
        b = other([self.image] * 3, prompt="cat", stream=True, verbose=False)
        ia, ib = iter(a), iter(b)
        for _ in range(2):
            self.assertEqual(next(ia).names, {0: "dog"})
            self.assertEqual(next(ib).names, {0: "cat"})
        a.close()
        b.close()
        m.model.fail = True
        with self.assertRaises(RuntimeError):
            m(self.image, prompt="horse", verbose=False)
        m.model.fail = False
        result = m(self.image, verbose=False)
        self.assertEqual(result.names, {0: "dog"})

    def test_raw_native_stream_completes_before_next_prediction(self):
        m = self.model
        a = m(
            [self.image] * 2,
            prompt="dog",
            raw=True,
            model_stream=True,
            verbose=False,
        )
        self.assertIsInstance(a, Iterator)
        self.assertEqual(next(a).names, {0: "dog"})
        self.assertEqual(next(a).names, {0: "dog"})
        a.close()
        m(self.image, prompt="cat", verbose=False)
        self.assertEqual(m.model.names, {0: "cat"})
        self.assertEqual(m.names, {})

    def test_raw_lazy_output_uses_hook_without_consuming_or_replacing_payload(self):
        m = self.model
        closed, emitted, native_streams = [], [], []
        sentinel = object()

        def predictions(*args, **kwargs):
            def generate():
                try:
                    emitted.append(sentinel)
                    yield sentinel
                finally:
                    closed.append(True)
            result = generate()
            native_streams.append(result)
            return result

        with patch.object(m.model, "predict", side_effect=predictions), patch.object(
            m, "output_hook", wraps=m.output_hook
        ) as hook:
            stream = m.predict([self.image], raw=True, model_stream=True, prompt="dog", verbose=False)
            hook.assert_called_once()
            self.assertTrue(hook.call_args.kwargs["native"])
            self.assertIs(stream, hook.call_args.args[1])
            self.assertIs(stream, native_streams[0])
            self.assertEqual(emitted, [])
            self.assertIs(next(stream), sentinel)
            stream.close()
        self.assertEqual(closed, [True])

    def test_raw_lazy_failure_closes_backend_and_allows_reuse(self):
        m = self.model
        closed = []

        def predictions(*args, **kwargs):
            def generate():
                try:
                    yield object()
                    raise RuntimeError("lazy backend failure")
                finally:
                    closed.append(True)
            return generate()

        with patch.object(m.model, "predict", side_effect=predictions):
            stream = m.predict([self.image] * 2, raw=True, model_stream=True, prompt="dog", verbose=False)
            next(stream)
            with self.assertRaisesRegex(RuntimeError, "lazy backend failure"):
                next(stream)
        self.assertEqual(closed, [True])
        # A different thread must be able to predict after the failed lazy call.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(m.predict, self.image, prompt="cat", verbose=False).result(timeout=2)
        self.assertEqual(result[0].names, {0: "cat"})

    def test_raw_calls_original_backend_without_copying_or_resetting_predictor(self):
        sentinel = object()

        class NativeWorld(FakeYOLO):
            def __init__(self, model_id):
                super().__init__(model_id)
                self.predictor = sentinel
                self.called_backends = []
                self.payload = iter([sentinel])

            def predict(self, source, **kwargs):
                self.called_backends.append(self)
                return self.payload

        with patch(
            "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorld",
            NativeWorld,
        ):
            model = models.load("ultralytics/yolov8s-worldv2")
        backend = model.model
        stream = model.predict([self.image], raw=True, model_stream=True, prompt="dog", verbose=False)
        self.assertIs(stream, backend.payload)
        self.assertIs(backend.called_backends[0], backend)
        self.assertIs(backend.predictor, sentinel)
        self.assertIs(next(stream), sentinel)

    def test_concurrent_calls_keep_their_prompt_and_native_ids(self):
        from concurrent.futures import ThreadPoolExecutor

        def predict(label):
            detector = self.make_model()
            result = detector(self.image, prompt=label, verbose=False)
            return label, result.names, result[0].metadata["prompt"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(predict, ["dog", "cat"] * 8))
        for label, names, prompt in rows:
            self.assertEqual(names, {0: label})
            self.assertEqual(prompt, [label])
        self.assertEqual(self.model.names, {})

    def test_custom_checkpoint_defaults_are_preserved_and_missing_defaults_rejected(
        self,
    ):
        for defaults in ({0: "robot"}, {}):

            class CustomWorld(DetectedWorld):
                def __init__(self, model_id):
                    super().__init__(model_id)
                    self.names = dict(defaults)

            with patch(
                "klygo.models.detection.detectors.ultralytics_yolo_world.YOLOWorld",
                CustomWorld,
            ):
                m = models.load(
                    "ultralytics/yolov8s-worldv2", weights="custom-world.pt"
                )
            m(self.image, prompt="dog", verbose=False)
            if defaults:
                reset = m(self.image, prompt=None, verbose=False)
                self.assertEqual(reset.names, defaults)
                self.assertEqual(m.model.names, defaults)
            else:
                with self.assertRaisesRegex(ValueError, "no default vocabulary"):
                    m(self.image, prompt=None, verbose=False)
            self.assertEqual(m.names, {})
