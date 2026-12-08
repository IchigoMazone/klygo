"""DETR loader, native identity, vocabulary and processor contracts."""

import gc
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from PIL import Image

from klygo import models
from klygo.models.detection.detectors import huggingface_detr as module
from klygo.models._benchmark_adapters import NativeAdapter
from klygo.models._benchmark_timing import StageTiming


class Native(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.config = SimpleNamespace(id2label={1: "person", 7: "car"})
        self.raw = SimpleNamespace(logits=torch.zeros(2, 1, 8))
        self.to = Mock(wraps=self.to)

    def forward(self, pixel_values, pixel_mask):
        self.inputs = pixel_values, pixel_mask
        return self.raw


class Processor:
    def __init__(self):
        self.post = Mock(side_effect=self.convert)

    def __call__(self, images, return_tensors, **kwargs):
        return {"pixel_values": torch.ones(len(images), 3, 8, 8),
                "pixel_mask": torch.ones(len(images), 8, 8, dtype=torch.long)}

    def convert(self, raw, *, target_sizes, threshold):
        return [{"boxes": torch.tensor([[1., 2., 4., 5.], [2., 3., 6., 7.]]),
                 "scores": torch.tensor([.8, .9]), "labels": torch.tensor([1, 7])}
                for _ in target_sizes]

    def post_process_object_detection(self, *args, **kwargs):
        return self.post(*args, **kwargs)


class TestDETR(unittest.TestCase):
    def load(self, **kwargs):
        self.native, self.processor = Native(), Processor()
        with (
            patch.object(module.AutoImageProcessor, "from_pretrained", return_value=self.processor) as processor_loader,
            patch.object(module.AutoModelForObjectDetection, "from_pretrained", return_value=self.native) as loader,
        ):
            detector = models.load("huggingface/detr-resnet-50", **kwargs)
        self.loader = loader
        self.processor_loader = processor_loader
        return detector

    def test_native_identity_preserves_postprocessor_output(self):
        detector = self.load(device="cpu", dtype="float32")
        images = [Image.new("RGB", (20, 10)), Image.new("RGB", (30, 15))]
        predictions = self.processor.convert(
            self.native.raw, target_sizes=[(10, 20), (15, 30)], threshold=.25,
        )
        self.processor.post.side_effect = None
        self.processor.post.return_value = predictions
        self.assertIs(detector.forward(images, native=True), predictions)
        self.processor.post.assert_called_once_with(
            self.native.raw, target_sizes=[(10, 20), (15, 30)], threshold=.25,
        )
        self.assertEqual(self.native.inputs[1].dtype, torch.int64)
        with patch.object(detector, "forward", wraps=detector.forward) as forward:
            self.assertIs(detector.predict(images, raw=True, verbose=False), predictions)
        self.assertIs(forward.call_args.kwargs["images"], images)
        self.assertTrue(forward.call_args.kwargs["native"])
        self.assertFalse(self.native.training)
        self.assertEqual(self.loader.call_args.kwargs["dtype"], "float32")
        self.assertNotIn("device", self.loader.call_args.kwargs)
        self.assertEqual(self.loader.call_args.args, ("facebook/detr-resnet-50",))
        self.assertEqual(self.processor_loader.call_args.args, ("facebook/detr-resnet-50",))

    def test_managed_prompt_preserves_sparse_vocabulary_and_sizes(self):
        detector = self.load()
        images = [Image.new("RGB", (20, 10)), Image.new("RGB", (30, 15))]
        frames = detector.predict(images, prompt=" CAR ", batch=2, verbose=False)
        self.assertEqual(detector.names, {1: "person", 7: "car"})
        self.assertEqual(frames.names, {1: "person", 7: "car"})
        with self.assertRaisesRegex(ValueError, "Unknown class"):
            detector.forward(images, prompt="unregistered class")
        self.assertEqual([frame.image_size for frame in frames], [(20, 10), (30, 15)])
        self.assertEqual(self.processor.post.call_args.kwargs["target_sizes"], [(10, 20), (15, 30)])
        self.assertEqual(self.processor.post.call_args.kwargs["threshold"], .25)

    def test_device_map_and_weights_use_checkpoint_for_both_loaders(self):
        detector = self.load(device_map="auto", dtype="float16", weights="local-checkpoint")
        self.native.to.assert_not_called()
        self.assertEqual(self.loader.call_args.args, ("local-checkpoint",))
        self.assertEqual(self.processor_loader.call_args.args, ("local-checkpoint",))
        self.assertNotIn("config", self.loader.call_args.kwargs)
        self.assertEqual(self.loader.call_args.kwargs["device_map"], "auto")
        self.assertEqual(self.loader.call_args.kwargs["dtype"], "float16")
        self.assertEqual(detector.names, {1: "person", 7: "car"})

    def test_real_custom_checkpoint_round_trip_without_downloads(self):
        from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor, ResNetConfig

        config = DetrConfig(
            backbone_config=ResNetConfig(
                embedding_size=8, hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1],
                out_features=["stage4"],
            ),
            use_timm_backbone=False, use_pretrained_backbone=False,
            d_model=32, encoder_layers=1, decoder_layers=1,
            encoder_attention_heads=4, decoder_attention_heads=4,
            encoder_ffn_dim=64, decoder_ffn_dim=64, num_queries=3,
            id2label={0: "person", 1: "car"}, label2id={"person": 0, "car": 1},
        )
        native = DetrForObjectDetection(config).eval()
        processor = DetrImageProcessor(size={"shortest_edge": 32, "longest_edge": 64})
        with TemporaryDirectory() as checkpoint:
            native.save_pretrained(checkpoint)
            processor.save_pretrained(checkpoint)
            detector = models.load(
                "huggingface/detr-resnet-50", weights=checkpoint, device="cpu",
            )
            self.assertEqual(detector.model.config.num_labels, 2)
            self.assertEqual(detector.processor.size, processor.size)
            for name, value in native.state_dict().items():
                torch.testing.assert_close(detector.model.state_dict()[name], value)
            images = [Image.new("RGB", (40, 32)), Image.new("RGB", (32, 48))]
            predictions = detector.forward(images, native=True, threshold=0.0)
            self.assertEqual(len(predictions), 2)
            for prediction in predictions:
                self.assertEqual(set(prediction), {"boxes", "scores", "labels"})
                self.assertEqual(tuple(prediction["boxes"].shape), (3, 4))
            frames = detector.forward(images, threshold=0.0)
            self.assertEqual(len(frames), 2)
            self.assertEqual([frame.image_size for frame in frames], [(40, 32), (32, 48)])
            self.assertEqual(detector.names, {0: "person", 1: "car"})
            # Release memory-mapped checkpoint tensors before Windows removes the directory.
            del detector
            gc.collect()

    def test_raw_adapter_matches_forward_and_reports_stages(self):
        detector = self.load()
        images = [Image.new("RGB", (20, 10))]
        trace = StageTiming(detector)
        batch = NativeAdapter(detector).prepare(images, None, trace)
        raw = batch.call()
        self.assertIsInstance(raw, list)
        self.processor.post.assert_called_once()
        frames = batch.convert(raw)
        self.processor.post.assert_called_once()
        expected = detector.forward(images)
        self.assertEqual(frames[0].names, expected[0].names)
        stages = trace.report()["stages"]
        for stage in ("preprocess", "transfer", "native_call", "native_postprocess", "output_conversion"):
            self.assertEqual(stages[stage]["status"], "MEASURED")


if __name__ == "__main__":
    unittest.main()
