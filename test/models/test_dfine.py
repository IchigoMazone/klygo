"""D-FINE registry and lifecycle contracts without downloading checkpoints."""
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image
from klygo import models
from klygo.models.detection import results as outputs
from klygo.models import detection
from klygo.models.detection.hooks import _restore_keras_boxes


class NativeDFine:
    num_classes = 80
    def __init__(self):
        self.prediction_decoder = SimpleNamespace(confidence_threshold=.5, iou_threshold=.5, bounding_box_format="yxyx")
        self.preprocessor = SimpleNamespace(image_converter=SimpleNamespace(
            image_size=(64,64), crop_to_aspect_ratio=True, pad_to_aspect_ratio=False))
        self.preprocessor.image_converter.get_config = lambda: {"image_size": (64,64)}
        self.stages = []
        self.failure = None
    def to(self, device):
        self.device = device
        return self
    def preprocess_samples(self, inputs):
        self.stages.append("preprocess")
        if self.failure == "preprocess": raise RuntimeError("preprocess failed")
        return np.zeros((len(inputs),64,64,3), dtype=np.float32)
    def __call__(self, inputs, training=False):
        self.stages.append("forward")
        if self.failure == "forward": raise RuntimeError("forward failed")
        self.last_output = inputs
        return inputs
    def decode_predictions(self, raw, prepared):
        self.stages.append("decode")
        if self.failure == "decode": raise RuntimeError("decode failed")
        n=len(prepared)
        return dict(boxes=np.tile([[0.,0.,64.,64.],[8.,8.,16.,16.],[0.,0.,0.,0.]],(n,1,1)),
                    confidence=np.tile([.9,.3,-1.],(n,1)), labels=np.tile([1 if self.num_classes == 91 else 0,2,-1],(n,1)))


class TestDFine(unittest.TestCase):
    def detector(self, native=None):
        native=native or NativeDFine()
        keras=SimpleNamespace(backend=SimpleNamespace(backend=lambda:"torch"),
            device=lambda device:nullcontext(), ops=SimpleNamespace(convert_to_tensor=lambda x,dtype:np.asarray(x,dtype=dtype)),
            utils=SimpleNamespace(unpack_x_y_sample_weight=lambda x:(x,None,None)))
        hub=SimpleNamespace(models=SimpleNamespace(DFineObjectDetector=SimpleNamespace(from_preset=Mock(return_value=native))))
        with patch.dict(sys.modules, {"keras": keras, "keras_hub": hub}):
            result = models.load('keras-hub/dfine-nano-coco', device="cpu")
        self.assertEqual(result.metadata.get("model", {}).get("device"), "cpu")
        self.assertEqual(native.device, "cpu")
        return result,native

    def test_unsupported_backend_is_rejected_before_loading(self):
        native = NativeDFine()
        self.detector(native)
        loader = Mock(return_value=native)
        backend = SimpleNamespace(backend=SimpleNamespace(backend=lambda: "jax"))
        hub = SimpleNamespace(models=SimpleNamespace(
            DFineObjectDetector=SimpleNamespace(from_preset=loader),
        ))
        with patch.dict(sys.modules, {"keras": backend, "keras_hub": hub}), patch(
            "klygo.models.detection.detectors.keras_hub_dfine.keras", backend
        ), patch("klygo.models.detection.detectors.keras_hub_dfine.keras_hub", hub):
            with self.assertRaisesRegex(ValueError, "KERAS_BACKEND=torch"):
                models.load("keras-hub/dfine-nano-coco")
        loader.assert_not_called()

    def test_registry_lazy_class_and_geometry_batch_order(self):
        self.assertIn("DFineDetect",detection.__all__)
        detector,native=self.detector()
        images=[Image.new("RGB",(100,50)),Image.new("RGB",(50,100)),Image.new("RGB",(100,50))]
        result=detector.forward(images)
        self.assertEqual([frame.image_size for frame in result],[(100,50),(50,100),(100,50)])
        self.assertEqual([frame.frame_index for frame in result], [0, 1, 2])
        self.assertEqual(result[0].boxes[0],(25.,0.,75.,50.))
        self.assertEqual(result[1].boxes[0],(0.,25.,50.,75.))
        self.assertEqual(result[0].labels,["person","car"])
        self.assertEqual(native.stages,["preprocess","forward","decode"]*2)
        self.assertEqual((native.prediction_decoder.confidence_threshold,native.prediction_decoder.iou_threshold),(.5,.5))
        managed = detector.predict(images, batch=3, threshold=.5, prompt=["person"], verbose=False)
        self.assertIsInstance(managed,outputs.Detections)
        self.assertTrue(all(frame.labels==["person","car"] for frame in managed))
        self.assertEqual(detector.metadata["post"]["threshold"],.25)

    def test_native_returns_model_output_unchanged(self):
        detector, native = self.detector()
        image = Image.new("RGB", (64, 64))
        with patch.object(native, "decode_predictions", side_effect=AssertionError("decoder called")):
            result = detector.predict(image, native=True, verbose=False)

        self.assertIs(result, native.last_output)

    def test_native_does_not_require_or_touch_prediction_decoder(self):
        detector, native = self.detector()
        del native.prediction_decoder
        with patch.object(native, "decode_predictions", side_effect=AssertionError("decoder called")):
            raw = detector.predict(Image.new("RGB", (64, 64)), native=True, verbose=False)
        self.assertIs(raw, native.last_output)
        self.assertEqual(native.stages, ["preprocess", "forward"])

    def test_raw_groups_numpy_images_by_dimensions(self):
        detector, native = self.detector()
        images = [np.zeros((32, 40, 3)), np.zeros((40, 32, 3))]

        result = detector.predict(images, raw=True, verbose=False)

        self.assertEqual(len(result), 2)
        self.assertEqual(native.stages, ["preprocess", "forward"] * 2)

    def test_errors_propagate_and_decoder_state_is_restored(self):
        detector,native=self.detector()
        for stage in ("preprocess","forward","decode"):
            native.failure=stage
            with self.assertRaisesRegex(RuntimeError,stage): detector.forward([Image.new("RGB",(64,64))])
            self.assertEqual((native.prediction_decoder.confidence_threshold,native.prediction_decoder.iou_threshold),(.5,.5))
        native.failure=None
        with self.assertRaises(ValueError): detector.forward([Image.new("RGB",(64,64))],prompt=["unknown"])
        self.assertEqual(list(detector.forward([])),[])

    def test_inverse_resize_crop_pad_and_stretch(self):
        converter=SimpleNamespace(image_size=(64,64),crop_to_aspect_ratio=True,pad_to_aspect_ratio=False)
        np.testing.assert_allclose(_restore_keras_boxes(np.array([[0.,0.,64.,64.]]), (101,50), converter), [[25.,0.,75.,50.]])
        converter.crop_to_aspect_ratio=False
        np.testing.assert_allclose(_restore_keras_boxes(np.array([[0.,0.,64.,64.]]), (100,50), converter), [[0.,0.,100.,50.]])
        converter.pad_to_aspect_ratio=True
        np.testing.assert_allclose(_restore_keras_boxes(np.array([[0.,16.,64.,48.]]), (100,50), converter), [[0.,0.,100.,50.]])

    def test_benchmark_factory_and_independent_native_reference(self):
        from benchmarks.gpu_suite.run import build, canonical
        from klygo.models._benchmark_adapters import NativeAdapter
        from klygo.models._benchmark_timing import StageTiming
        detector, native = self.detector()
        with patch.object(models, "load", return_value=detector) as load:
            self.assertIs(build("d-fine", SimpleNamespace(device="cpu"))[0], detector)
            load.assert_called_once_with("keras-hub/dfine-nano-coco", device="cpu", threshold=.25, iou=.5)
        # The independent reference is distinct from public Raw mode.
        with patch.object(detector, "forward", side_effect=AssertionError("wrapper used by raw reference")), patch.dict(sys.modules, {"keras": detector._keras}):
            detector._keras.ops.convert_to_numpy = np.asarray
            context = NativeAdapter(detector).prepare(
                [Image.new("RGB", (100,50))], None, StageTiming(detector, enabled=False)
            )
            result = context.convert(context.call())
            report = canonical(result[0])
        self.assertEqual(report["boxes"][0], [25.,0.,75.,50.])
        self.assertEqual(report["labels"], ["person", "car"])


if __name__ == "__main__": unittest.main()
