"""Torchvision output hook tests without selecting a model architecture."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torchvision"), "install klygo[torchvision]")
class TestTorchvisionBackend(unittest.TestCase):
    def test_detection_output_hook_accepts_a_caller_owned_module(self):
        import torch
        from klygo.models.detection.hooks import DetectionOutput

        class CallerModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, images):
                return [
                    {"boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
                     "scores": torch.tensor([0.9]),
                     "labels": torch.tensor([7])}
                    for _ in images
                ]

        model = CallerModel().eval()
        inputs = [torch.zeros((3, 8, 8))]
        with torch.inference_mode():
            raw = model(inputs)
        results = DetectionOutput().format(raw)
        self.assertEqual(results[0]["labels"], ["7"])
        self.assertEqual(results[0]["class_ids"].tolist(), [7])
        self.assertEqual(results[0]["boxes"].tolist(), [[1.0, 2.0, 3.0, 4.0]])


if __name__ == "__main__":
    unittest.main()
