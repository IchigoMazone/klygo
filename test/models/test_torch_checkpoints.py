"""Torch checkpoint class maps and custom prediction heads without downloads."""

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from klygo import files, models
from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2
from test.models.test_faster_rcnn import FakeFasterRCNN


class TestTorchCheckpoints(unittest.TestCase):
    def test_tiny_custom_head_weights_and_names_round_trip(self):
        native = TinyYOLOV2([[1., 1.]] * 5, num_classes=2).eval()
        with TemporaryDirectory() as directory:
            path = files.path(directory) / "best.pth"
            for names in (["cat", "dog"], {0: "cat", 1: "dog"}):
                with self.subTest(names=names):
                    torch.save({"state_dict": native.state_dict(), "names": names, "preprocessing": {"image_size": 32}}, path)
                    detector = models.load("torch/tiny-yolov2-voc", weights=path)
                    self.assertEqual(detector.names, {0: "cat", 1: "dog"})
                    self.assertEqual(detector.model.num_classes, 2)
                    torch.testing.assert_close(detector.model.model[-1].weight, native.model[-1].weight)
                    image = Image.new("RGB", (40, 32))
                    raw = detector.predict(image, native=True, verbose=False)
                    self.assertEqual(tuple(raw.shape), (1, 5, 6))
                    result = detector.predict(image, verbose=False)
                    self.assertEqual(result.names, {0: "cat", 1: "dog"})
                    override = models.load("torch/tiny-yolov2-voc", weights=path, image_size=64)
                    self.assertEqual(tuple(override.predict(image, native=True, verbose=False).shape), (1, 20, 6))

    def test_keras_full_model_restores_custom_head_names_and_preprocessing(self):
        from klygo.models.detection.detectors.keras_tiny_yolov2 import TinyYOLOV2 as KerasTiny
        native = KerasTiny([[1., 1.]] * 5, num_classes=2, class_names={0: "cat", 1: "dog"})
        native.build((None, 32, 32, 3))
        with TemporaryDirectory() as directory:
            path = files.path(directory)/"best.keras"
            native.save(path)
            files.save(str(path)+".json", {"preprocessing":{"image_size":32}}, verbose=False)
            detector = models.load("keras/tiny-yolov2-voc", weights=path)
            self.assertEqual(detector.names, {0:"cat", 1:"dog"})
            self.assertEqual(detector.model.num_classes, 2)
            raw = detector.predict(Image.new("RGB",(40,32)), native=True, verbose=False)
            self.assertEqual(tuple(raw.shape),(1,5,6))

    def test_faster_rcnn_restores_custom_head_and_foreground_ids(self):
        native = FakeFasterRCNN()
        native.roi_heads = torch.nn.Module()
        native.roi_heads.box_predictor = torch.nn.Module()
        native.roi_heads.box_predictor.cls_score = torch.nn.Linear(1, 3)
        with TemporaryDirectory() as directory:
            path = files.path(directory) / "best.pth"
            torch.save({"state_dict": native.state_dict(), "names": {1: "cat", 2: "dog"}}, path)
            restored = FakeFasterRCNN()
            restored.roi_heads = torch.nn.Module()
            restored.roi_heads.box_predictor = torch.nn.Module()
            restored.roi_heads.box_predictor.cls_score = torch.nn.Linear(1, 3)
            with patch(
                "klygo.models.detection.detectors.torchvision_faster_rcnn.fasterrcnn_mobilenet_v3_large_fpn",
                return_value=restored,
            ) as builder:
                detector = models.load("torchvision/faster-rcnn-mobilenet-v3-large-fpn", weights=path)
            builder.assert_called_once_with(weights=None, weights_backbone=None, num_classes=3)
            torch.testing.assert_close(
                restored.roi_heads.box_predictor.cls_score.weight,
                native.roi_heads.box_predictor.cls_score.weight,
            )
            self.assertEqual(detector.names, {1: "cat", 2: "dog"})
            result = detector.predict(Image.new("RGB", (20, 20)), verbose=False)
            self.assertEqual(result.names, {1: "cat", 2: "dog"})
            self.assertEqual(result[0].class_ids, [1, 2])


if __name__ == "__main__":
    unittest.main()
