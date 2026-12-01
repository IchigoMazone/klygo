"""Native custom inference, session ownership and removed legacy module checks."""

from contextlib import contextmanager
import importlib
import subprocess
import sys
import unittest

from PIL import Image

from klygo import models


class SessionDetector(models.Detector):
    def __init__(self, fail=False):
        super().__init__(backend="Custom", model_id="session-test")
        self.events = []
        self.fail = fail

    @contextmanager
    def _prediction_session(self, options):
        self.events.append("open")

        def infer(images, prompt=None):
            self.events.append("infer")
            if self.fail:
                raise ValueError("inference failed")
            return [{"boxes": []} for _ in images]

        try:
            yield infer
        finally:
            self.events.append("close")

    def forward(self, images, prompt=None):
        raise AssertionError("The session inference callable should be used")


class TestPredictionSession(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new("RGB", (12, 8)) for _ in range(3)]

    def test_one_session_for_multiple_batches(self):
        detector = SessionDetector()
        result = detector.predict(self.images, workers=0, verbose=False)
        self.assertEqual(len(result), 3)
        self.assertEqual(detector.events, ["open", "infer", "infer", "infer", "close"])

    def test_in_memory_native_prediction_uses_and_closes_session(self):
        detector = SessionDetector()
        result = detector.predict(self.images, native=True, verbose=False)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result, list)
        self.assertEqual(result, [{"boxes": []}, {"boxes": []}, {"boxes": []}])
        self.assertEqual(detector.events, ["open", "infer", "close"])

    def test_lazy_session_closes_when_stream_stops_early(self):
        detector = SessionDetector()
        result = detector.predict(self.images, stream=True, workers=0, verbose=False)
        self.assertEqual(detector.events, [])
        iterator = iter(result)
        next(iterator)
        result.close()
        self.assertEqual(detector.events, ["open", "infer", "close"])

    def test_session_closes_on_inference_error(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                detector = SessionDetector(fail=True)
                with self.assertRaisesRegex(ValueError, "inference failed"):
                    result = detector.predict(self.images, stream=stream, workers=0, verbose=False)
                    if stream:
                        list(result)
                self.assertEqual(detector.events, ["open", "infer", "close"])

    def test_forward_only_custom_model_needs_no_execution_adapter(self):
        class Custom(models.Detector):
            def forward(self, images, prompt=None):
                return [{"boxes": []} for _ in images]

        detector = Custom(backend="Custom")
        self.assertEqual(len(detector.predict(self.images, verbose=False)), 3)

    def test_removed_legacy_packages_are_not_importable(self):
        for mod in (
            "klygo.models.backend",
            "klygo.models._compat",
            "klygo.models._frameworks",
            "klygo.models.runtime",
            "klygo.outputs",
        ):
            with self.subTest(mod=mod):
                with self.assertRaises(ModuleNotFoundError):
                    importlib.import_module(mod)

    def test_detection_helpers_import_does_not_load_frameworks(self):
        code = '''
import sys
from klygo.models.detection import hooks, functional
assert not {"torch", "keras", "tensorflow", "jax", "ultralytics", "transformers"}.intersection(sys.modules)
from klygo import models
from PIL import Image
class Custom(models.Detector):
    def forward(self, images, prompt=None):
        return [{"boxes": []} for _ in images]
assert len(Custom().predict(Image.new("RGB", (8, 8)), verbose=False)) == 1
'''
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
