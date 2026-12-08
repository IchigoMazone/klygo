"""Raw source identity, native batch payloads and shared prediction lifecycle."""

from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import models
from klygo.models.detection import results


class PayloadDetector(models.Detector):
    def __init__(self, payload=None):
        super().__init__(backend="Custom", model_id="mode-test")
        self.payload = payload
        self.calls = []
        self.events = []
        self.fail = False

    @contextmanager
    def _prediction_session(self, options):
        self.events.append("open")
        try:
            yield self.forward
        finally:
            self.events.append("close")

    def forward(self, images, prompt=None, native=False, **kwargs):
        self.calls.append((images, prompt, native, kwargs))
        if self.fail:
            self.names = {99: "failed"}
            raise RuntimeError("inference failed")
        if native:
            return self.payload
        return [{"boxes": []} for _ in images]


class TestInferenceModes(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new("RGB", (12, 8)) for _ in range(5)]

    def test_raw_preserves_original_sources_and_payload_identity(self):
        sources = [
            object(),
            "image.jpg",
            self.images[0],
            self.images,
            np.zeros((2, 3)),
            {"pixels": object()},
        ]
        payloads = [
            object(),
            {"boxes": object()},
            [object()],
            np.ones((2, 3)),
            iter([object()]),
            None,
        ]
        for source, payload in zip(sources, payloads):
            with self.subTest(source=type(source), payload=type(payload)):
                model = PayloadDetector(payload)
                with (
                    patch(
                        "klygo.models.detection.base.utils.resolve_images"
                    ) as resolve,
                    patch("klygo.models.detection.base._prepared_batches") as batches,
                    patch(
                        "klygo.models.detection.base._materialize_model_images"
                    ) as materialize,
                ):
                    self.assertIs(
                        model.predict(source, raw=True, verbose=False), payload
                    )
                resolve.assert_not_called()
                batches.assert_not_called()
                materialize.assert_not_called()
                self.assertIs(model.calls[0][0], source)
                self.assertTrue(model.calls[0][2])
                self.assertNotIn("raw", model.calls[0][3])
                self.assertEqual(model.events, ["open", "close"])

    def test_raw_does_not_consume_generator_payload(self):
        seen = []

        def generate():
            seen.append(True)
            yield 123

        payload = generate()
        model = PayloadDetector(payload)
        self.assertIs(model.predict(object(), raw=True, verbose=False), payload)
        self.assertEqual(seen, [])
        self.assertEqual(list(payload), [123])

    def test_native_batch_container_preserves_every_payload(self):
        for payload in ({"logits": object()}, np.zeros((7, 2)), [object()], None):
            model = PayloadDetector(payload)
            result = model.predict(
                self.images, native=True, batch=2, workers=0, verbose=False
            )
            self.assertEqual(len(result), 3)
            self.assertTrue(all(item is payload for item in result))
            self.assertEqual([len(call[0]) for call in model.calls], [2, 2, 1])
            self.assertTrue(all(call[2] for call in model.calls))
            self.assertEqual(model.events, ["open", "close"])
            single = model.predict(self.images, native=True, batch=5, verbose=False)
            self.assertIs(single, payload)

    def test_native_empty_source_has_no_forward_call(self):
        model = PayloadDetector(object())
        self.assertEqual(model.predict([], native=True, verbose=False), [])
        self.assertEqual(model.calls, [])

    def test_native_and_managed_use_same_prepared_inputs_and_order(self):
        model = PayloadDetector(object())
        for native in (True, False):
            result = model.predict(
                self.images,
                native=native,
                batch=2,
                workers=2,
                prefetch=2,
                vid_stride=2,
                max_frames=2,
                verbose=False,
            )
            if not native:
                self.assertIsInstance(result, results.Detections)
                self.assertEqual([frame.frame_index for frame in result], [0, 2])
        first, second = model.calls
        self.assertEqual(
            [image.size for image in first[0]], [image.size for image in second[0]]
        )
        self.assertEqual(len(first[0]), 2)
        self.assertEqual((first[2], second[2]), (True, False))

    def test_native_stream_is_lazy_and_closes_one_session_early(self):
        payload = {"many_queries": np.zeros((27, 4))}
        model = PayloadDetector(payload)
        stream = model.predict(
            self.images, native=True, stream=True, batch=2, workers=0, verbose=False
        )
        self.assertEqual(model.calls, [])
        self.assertIs(next(stream), payload)
        self.assertEqual(len(model.calls), 1)
        stream.close()
        self.assertEqual(model.events, ["open", "close"])

    def test_native_stream_closes_source_iterator_on_early_close(self):
        closed = []

        def source():
            try:
                yield from self.images
            finally:
                closed.append(True)

        model = PayloadDetector(object())
        stream = model.predict(
            source(), native=True, stream=True, workers=0, verbose=False
        )
        next(stream)
        stream.close()
        self.assertEqual(closed, [True])

    def test_raw_preserves_torch_tensor_device_dtype_and_grad(self):
        import torch

        source = torch.ones((1, 3, 8, 8), dtype=torch.float64, requires_grad=True)
        model = PayloadDetector(source)
        self.assertIs(model.predict(source, raw=True, verbose=False), source)
        self.assertIs(model.calls[0][0], source)
        self.assertTrue(source.requires_grad)
        self.assertEqual(source.dtype, torch.float64)

    def test_native_stream_preserves_payload_generators(self):
        payload = iter([1, 2])
        model = PayloadDetector(payload)
        stream = model.predict(self.images[:1], native=True, stream=True, verbose=False)
        self.assertIs(next(stream), payload)
        self.assertEqual(list(payload), [1, 2])
        self.assertEqual(list(stream), [])
        self.assertEqual(model.events, ["open", "close"])

    def test_successive_modes_never_leak_native_flag(self):
        model = PayloadDetector(object())
        model.predict(self.images, raw=True, verbose=False)
        model.predict(self.images[:1], native=True, verbose=False)
        managed = model.predict(self.images[:1], verbose=False)
        self.assertIsInstance(managed, results.Detections)
        self.assertEqual([call[2] for call in model.calls], [True, True, False])
        self.assertNotIn("raw", model.predict_config)
        self.assertNotIn("native", model.predict_config)

    def test_errors_restore_state_and_close_session_in_every_mode(self):
        for controls in (
            {"raw": True},
            {"native": True},
            {"native": True, "stream": True},
            {},
        ):
            with self.subTest(controls=controls):
                model = PayloadDetector(object())
                model.names = {0: "person"}
                before = model.predict_config
                model.fail = True
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    output = model.predict(self.images, verbose=False, **controls)
                    if controls.get("stream"):
                        next(output)
                self.assertEqual(model.names, {0: "person"})
                self.assertEqual(model.predict_config, before)
                self.assertEqual(model.events, ["open", "close"])

    def test_rejects_invalid_mode_combinations_before_forward(self):
        model = PayloadDetector()
        controls = [
            dict(raw=True, native=True),
            dict(raw=True, stream=True),
            dict(raw=True, packed=True),
            dict(native=True, packed=True),
            dict(stream=True, packed=True),
        ]
        for name, value in [
            ("batch", 2),
            ("workers", 0),
            ("prefetch", 0),
            ("vid_stride", 2),
            ("max_frames", 2),
        ]:
            controls.append(dict(raw=True, **{name: value}))
        for options in controls:
            with self.subTest(options=options), self.assertRaises(ValueError):
                model.predict(self.images, verbose=False, **options)
        with self.assertRaises(TypeError):
            model.predict(self.images, raw=1)
        self.assertEqual(model.calls, [])


if __name__ == "__main__":
    unittest.main()
