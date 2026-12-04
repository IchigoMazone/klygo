"""Native custom inference, session ownership and removed legacy module checks."""

from contextlib import contextmanager
import importlib
import subprocess
import sys
import unittest

from PIL import Image

from klygo import models
from klygo.models.detection.hooks import ClassPrompt, DetectionOutput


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


class FixedVocabularyDetector(models.Detector):
    def __init__(self):
        super().__init__(backend="Custom", model_id="fixed-vocabulary")
        self.original_names = {0: "person", 2: "car"}
        self.names = dict(self.original_names)
        self.prompt_hook = ClassPrompt()
        self.output_hook = DetectionOutput()

    def forward(self, images, prompt=None, native=False):
        self.names, _ = self.prompt_hook.prepare(prompt, names=self.original_names)
        self.last_output = [
            {"boxes": [[1, 1, 4, 4]], "scores": [0.9], "labels": [0]}
            for _ in images
        ]
        return self.output_hook(
            images, self.last_output, native=native, names=self.original_names,
        )


class TestPredictionSession(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new("RGB", (12, 8)) for _ in range(3)]

    def test_prompt_ids_names_switch_clear_and_native_identity(self):
        detector = FixedVocabularyDetector()
        result = detector.predict(self.images, prompt=2, verbose=False)
        self.assertEqual(detector.names, {2: "car"})
        self.assertEqual(detector.predict_config["prompt"], [2])
        # A backend may return another known class; conversion must preserve its label and ID.
        self.assertEqual(result[0].names, {0: "person"})
        detector.predict(self.images, prompt=" PERSON . ", verbose=False)
        self.assertEqual(detector.names, {0: "person"})
        detector.predict(self.images, prompt=None, verbose=False)
        self.assertEqual(detector.names, detector.original_names)
        raw = detector.predict(self.images, prompt=2, native=True, verbose=False)
        self.assertIs(raw, detector.last_output)
        self.assertEqual(detector.names, {2: "car"})
        with self.assertRaises(ValueError):
            detector.predict(self.images, prompt="unknown", verbose=False)
        self.assertEqual(detector.names, {2: "car"})

    def test_stream_keeps_its_prompt_and_restores_current_names(self):
        detector = FixedVocabularyDetector()
        stream = detector.predict(self.images, prompt=2, stream=True, verbose=False)
        detector.predict(self.images[0], prompt="person", verbose=False)
        frames = list(stream)
        self.assertEqual([frame.metadata["prompt"] for frame in frames], [[2]] * 3)
        self.assertEqual(detector.names, {0: "person"})
        self.assertEqual(detector.original_names, {0: "person", 2: "car"})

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
from klygo.models.detection.hooks import ClassPrompt, DetectionOutput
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
