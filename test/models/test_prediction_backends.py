"""SuperGradients and RF-DETR native prediction contracts without weight downloads."""

import importlib
import importlib.util
import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from klygo import models
from klygo.models.detection._labels import COCO, COCO_CATEGORY_NAMES
from klygo.models.detection.hooks import (
    SuperGradientsDetectionOutput,
    SupervisionDetectionOutput,
)


def sg_module():
    modules = {
        "super_gradients": SimpleNamespace(),
        "super_gradients.training": SimpleNamespace(models=SimpleNamespace(get=Mock())),
    }
    with patch.dict("sys.modules", modules):
        module = importlib.import_module(
            "klygo.models.detection.detectors.super_gradients_yolo_nas"
        )
    sys.modules[module.__name__] = module
    return module


def rf_module():
    with patch.dict(
        "sys.modules",
        {
            "rfdetr": SimpleNamespace(
                RFDETRBase=Mock(),
                RFDETRNano=Mock(),
                RFDETRSmall=Mock(),
                RFDETRMedium=Mock(),
                RFDETRLarge=Mock(),
            )
        },
    ):
        module = importlib.import_module(
            "klygo.models.detection.detectors.roboflow_rf_detr"
        )
    sys.modules[module.__name__] = module
    return module


def detection(class_ids=(0, 1), names=("cat", "dog")):
    return SimpleNamespace(
        xyxy=np.array([[-1, 1, 8, 9], [2, 2, 7, 8]], dtype=np.float32),
        confidence=np.array([0.01, 0.9], dtype=np.float32),
        class_id=np.array(class_ids),
        data={"class_name": np.array(names)},
    )


class ImagesPrediction:
    def __init__(self, frames):
        self.frames = frames

    def __iter__(self):
        return iter(self.frames)


class NativeSG(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self._class_names = ("cat", "dog")
        self.processing = None

    def set_dataset_processing_params(self, **processing):
        self.processing = processing
        self._class_names = processing.get("class_names", self._class_names)

    def predict(self, images, conf=None, iou=None, fp16=True, **options):
        self.source = images
        self.options = {"conf": conf, "iou": iou, "fp16": fp16, **options}
        count = len(images) if isinstance(images, list) else 1
        self.last = ImagesPrediction(
            [
                SimpleNamespace(
                    prediction=SimpleNamespace(
                        bboxes_xyxy=detection().xyxy,
                        confidence=detection().confidence,
                        labels=np.array([0, 1]),
                    )
                )
                for _ in range(count)
            ]
        )
        return self.last


class NativeRF:
    def __init__(self, **options):
        self.options = options
        self.class_names = {0: "cat", 1: "dog"}
        self.model_config = SimpleNamespace(num_classes=2)
        self.model = SimpleNamespace(model=torch.nn.Linear(1, 1))

    def predict(self, images, threshold=0.5, **options):
        self.source = images
        self.predict_options = {"threshold": threshold, **options}
        self.last = (
            [detection() for _ in images] if isinstance(images, list) else detection()
        )
        return self.last


class TestNativePredictionHooks(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (20, 10))

    def test_sg_conversion_keeps_scores_geometry_and_native_object(self):
        native = NativeSG().predict([self.image])
        hook = SuperGradientsDetectionOutput()
        frame = hook([self.image], native, names={0: "cat", 1: "dog"}, threshold=1)[0]
        self.assertEqual(frame.labels, ["cat", "dog"])
        self.assertEqual(frame.class_ids, [0, 1])
        np.testing.assert_allclose(frame.scores, [0.01, 0.9])
        np.testing.assert_allclose(frame.boxes[0], [-1, 1, 8, 9])
        self.assertIs(hook([object()], native, native=True), native)

    def test_supervision_reserved_background_slot_keeps_foreground_and_native(self):
        hook=SupervisionDetectionOutput()
        native=detection(class_ids=(0,2),names=("cat","__background__"))
        frame=hook([self.image],native,names={0:"cat",1:"dog"},background_id=2)[0]
        self.assertEqual(frame.class_ids,[0])
        self.assertAlmostEqual(frame.scores[0],.01)
        np.testing.assert_array_equal(native.class_id,[0,2])
        self.assertIs(hook([object()],native,native=True,background_id=2),native)
        foreground=hook([self.image],native,names={0:"cat",2:"toothbrush"},background_id=2)[0]
        self.assertEqual(foreground.class_ids,[0,2])

    def test_supervision_single_batch_sparse_ids_and_empty(self):
        hook = SupervisionDetectionOutput()
        native = detection(class_ids=(3, 99), names=("native_cat", "new label"))
        frame = hook([self.image], native, names={3: "custom cat"})[0]
        self.assertEqual(frame.names, {3: "custom cat", 99: "new label"})
        np.testing.assert_allclose(frame.scores, [0.01, 0.9])
        empty = SimpleNamespace(
            xyxy=np.empty((0, 4)), confidence=np.empty(0), class_id=None, data={}
        )
        batch = hook([self.image, self.image], [native, empty], names={3: "custom cat"})
        self.assertEqual(len(batch[1]), 0)
        self.assertIs(hook([object()], native, native=True), native)
        with self.assertRaises(ValueError):
            hook(
                [self.image],
                SimpleNamespace(
                    xyxy=np.ones((1, 4)), confidence=np.ones(1), class_id=None
                ),
            )

    @unittest.skipUnless(
        importlib.util.find_spec("supervision"), "supervision not installed"
    )
    def test_real_supervision_result(self):
        import supervision as sv

        native = sv.Detections(
            xyxy=np.array([[1.0, 2.0, 5.0, 6.0]]),
            confidence=np.array([0.8]),
            class_id=np.array([18]),
            data={"class_name": np.array(["dog"])},
        )
        hook = SupervisionDetectionOutput()
        self.assertEqual(
            hook([self.image], native, names={18: "dog"})[0].names, {18: "dog"}
        )
        self.assertEqual(len(hook([self.image], sv.Detections.empty())[0]), 0)
        self.assertIs(hook([object()], native, native=True), native)


class TestPredictionBackends(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (20, 10))

    def test_all_registry_variants_and_loader_arguments(self):
        sg = sg_module()
        loader = Mock(side_effect=lambda *args, **kwargs: NativeSG())
        with patch.object(sg.sg_models, "get", loader):
            for size in ("s", "m", "l"):
                detector = models.load(f"super-gradients/yolo-nas-{size}")
                self.assertIsInstance(detector, sg.SuperGradientsYOLONASDetect)
                self.assertEqual(loader.call_args.args, (f"yolo_nas_{size}",))
                self.assertEqual(
                    loader.call_args.kwargs,
                    {
                        "checkpoint_path": None,
                        "pretrained_weights": "coco",
                        "num_classes": None,
                    },
                )
        rf = rf_module()
        constructors = {
            name: Mock(side_effect=NativeRF)
            for name in (
                "RFDETRBase",
                "RFDETRNano",
                "RFDETRSmall",
                "RFDETRMedium",
                "RFDETRLarge",
            )
        }
        with patch.multiple(rf, **constructors):
            for size in ("base", "nano", "small", "medium", "large"):
                detector = models.load(f"rfdetr/{size}")
                self.assertIsInstance(detector, rf.RFDETRDetect)
                constructors[f"RFDETR{size.capitalize()}"].assert_called_once_with()

    def test_sg_native_identity_managed_names_and_processing(self):
        module = sg_module()
        native = NativeSG()
        with patch.object(module.sg_models, "get", return_value=native) as loader:
            detector = models.load(
                'super-gradients/yolo-nas-s',
                weights="custom.pth",
                model_processing={"class_names": ["cat", "dog"]},
            )
        self.assertIsNone(loader.call_args.kwargs["pretrained_weights"])
        self.assertEqual(loader.call_args.kwargs["checkpoint_path"], "custom.pth")
        self.assertEqual(native.processing, {"class_names": ["cat", "dog"]})
        result = detector.predict(
            [self.image] * 2,
            prompt=" DOG . ",
            batch=2,
            threshold=0.95,
            iou=0.2,
            post_fp16=True,
            verbose=False,
        )
        self.assertEqual(detector.names, {0: "cat", 1: "dog"})
        self.assertEqual(result[0].labels, ["cat", "dog"])
        self.assertEqual(native.options, {"conf": 0.95, "iou": 0.2, "fp16": True})
        raw = detector.predict(self.image, raw=True, verbose=False)
        self.assertIs(raw, native.last)
        self.assertIs(native.source, self.image)
        with self.assertRaises(ValueError):
            detector.predict(self.image, prompt="unknown", verbose=False)

    def test_rf_single_native_type_sparse_coco_names_and_post_options(self):
        module = rf_module()
        native = NativeRF()
        native.class_names = list(COCO)
        native.model_config.num_classes = 90
        native_result = detection((18, 90), ("dog", "toothbrush"))
        native.predict = Mock(return_value=native_result)
        with patch.object(module, "RFDETRNano", return_value=native) as loader:
            detector = models.load('rfdetr/nano', weights="custom.pth")
        loader.assert_called_once_with(pretrain_weights="custom.pth")
        raw = detector.predict(
            self.image, prompt="DOG", raw=True, threshold=0.8, verbose=False
        )
        self.assertIs(raw, native_result)
        self.assertEqual(detector.names, dict(COCO_CATEGORY_NAMES))
        self.assertIs(native.predict.call_args.args[0], self.image)
        self.assertEqual(native.predict.call_args.kwargs, {"threshold": 0.8})
        native.predict.return_value = raw
        native.predict.side_effect = None
        managed = detector.predict(self.image, post_antialias=True, verbose=False)
        self.assertEqual(managed[0].names, {18: "dog", 90: "toothbrush"})
        self.assertEqual(detector.names, dict(COCO_CATEGORY_NAMES))
        self.assertEqual(
            native.predict.call_args.kwargs, {"threshold": 0.8, "antialias": True}
        )

    def test_rf_dtype_facade_does_not_require_native_model_config(self):
        module=rf_module()
        native=NativeRF()
        prediction=detection(class_ids=(0,2),names=("cat","__background__"))
        facade=SimpleNamespace(predict=Mock(return_value=prediction))
        native.inference=Mock(return_value=facade)
        with patch.object(module,"RFDETRNano",return_value=native):
            detector=models.load("rfdetr/nano",dtype="float16")
        self.assertIs(detector.model,facade)
        self.assertIs(detector.predict(self.image,raw=True,verbose=False),prediction)
        self.assertEqual(detector.predict(self.image,verbose=False)[0].class_ids,[0])

    def test_rf_nested_device_dtype_and_sequential_stream(self):
        module = rf_module()
        with patch.object(module, "RFDETRSmall", side_effect=NativeRF):
            detector = models.load('rfdetr/small')
        self.assertIsNone(detector.metadata.get("model", {}).get("dtype"))
        detector.model.model.model.to(dtype=torch.float64)
        self.assertIsNone(detector.metadata.get("model", {}).get("dtype"))
        self.assertEqual(next(detector.model.model.model.parameters()).dtype, torch.float64)
        stream = detector.predict(
            [self.image] * 2, prompt=1, stream=True, verbose=False
        )
        self.assertEqual([frame.metadata["prompt"] for frame in stream], [[1], [1]])
        detector.predict(self.image, prompt=0, verbose=False)
        self.assertEqual(detector.names, {0: "cat", 1: "dog"})
        raw = detector.predict(self.image, raw=True, verbose=False)
        self.assertIs(raw, detector.model.last)
        self.assertFalse(isinstance(raw, list))
        detector.model.model.model.to(device="meta")
        self.assertIsNone(detector.metadata.get("model", {}).get("device"))
        detector.model.model = detector.model
        self.assertIsNone(detector.metadata.get("model", {}).get("device"))

    @unittest.skipUnless(
        os.environ.get("KLYGO_RFDETR_SCRATCH") == "1",
        "Opt in to real random-weight RF-DETR",
    )
    def test_real_rf_detr_random_weights_without_downloads(self):
        from rfdetr import RFDETRNano

        module = rf_module()
        with patch.object(module, "RFDETRNano", RFDETRNano):
            detector = models.load(
                'rfdetr/nano',
                device='cpu',
                dtype='float32',
                pretrain_weights=None,
                model_num_classes=2,
                model_resolution=32,
            )
        raw = detector.predict(self.image, raw=True, threshold=1, verbose=False)
        import supervision as sv

        from rfdetr import RFDETRInference
        self.assertIsInstance(detector.model, RFDETRInference)
        self.assertFalse(hasattr(detector, "predictor"))
        self.assertIsInstance(raw, sv.Detections)
        self.assertEqual(detector.predict(self.image, verbose=False).total_objects, 0)
        current = detector.model
        report = detector.benchmark(self.image, iterations=1, warmup=0)
        self.assertEqual(report["runtime_backend"], "torch")
        self.assertIs(detector.model, current)


if __name__ == "__main__":
    unittest.main()
