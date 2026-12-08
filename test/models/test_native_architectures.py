"""Native architecture execution and task-driven Florence-2 adapter contracts."""

import importlib.util
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from klygo import files, models, postprocessing as post
from klygo.models.detection.hooks import (
    DenseDetectionOutput, ImageBatchTransform, TorchImageBatchTransform,
    KerasImageBatchTransform, KerasImageInput,
)


def make_torch_decoder(anchors):
    import torch
    from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2

    model = TinyYOLOV2(anchors).eval()
    model.model = torch.nn.Identity()
    return model


class TestDenseDetectionOutput(unittest.TestCase):
    def test_decoded_dense_predictions_do_not_require_a_yolo_transform(self):
        dense = np.array([[[10, 20, 30, 40, 0.8, 0.6], [10, 20, 30, 40, 0.7, 0.2]]])
        images = [Image.new("RGB", (100, 80))]
        hook = DenseDetectionOutput(normalized=False)
        result = hook(images, dense, names=["cat", "dog"], threshold=0.5)
        self.assertEqual(result[0].labels, ["cat", "dog", "cat", "dog"])
        np.testing.assert_allclose(result[0].scores, [0.8, 0.6, 0.7, 0.2])
        np.testing.assert_allclose(result[0].boxes, [[10, 20, 30, 40]] * 4)
        limited = hook(
            images, dense, names=["cat", "dog"], threshold=0.5, max_detections=1
        )
        self.assertEqual(limited[0].labels, ["cat", "dog", "cat", "dog"])
        empty = hook(images, np.empty((1, 0, 6)), names=["cat", "dog"])
        self.assertEqual(len(empty[0]), 0)

    def test_native_bypasses_size_lookup_and_dense_validation(self):
        raw = object()
        hook = DenseDetectionOutput()
        self.assertIs(hook([object()], raw, native=True), raw)
        for invalid in (
            np.zeros((2, 6)),
            np.zeros((1, 2, 4)),
            np.full((1, 1, 6), np.nan),
            np.full((1, 1, 6), 2.0),
        ):
            with self.subTest(shape=invalid.shape), self.assertRaises(ValueError):
                hook.format(invalid, image_sizes=[(100, 80)])
        with self.assertRaises(ValueError):
            hook.format(np.zeros((1, 1, 6)), image_sizes=[])

    def test_image_batch_transform_enforces_the_native_input_contract(self):
        images = [Image.new("RGB", (4, 2), "white")]
        transform = ImageBatchTransform(processor=lambda image: np.asarray(image) / 255)
        batch = transform(images)
        self.assertEqual(batch.shape, (1, 2, 4, 3))
        self.assertEqual(batch.dtype, np.float32)
        for processor in (
            np.asarray,
            lambda image: np.zeros((3, 2, 4)),
            lambda image: np.full((2, 4, 3), np.nan),
        ):
            with self.subTest(processor=processor), self.assertRaises(ValueError):
                ImageBatchTransform(processor=processor)(images)


class TestNativeImageProcessors(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
        "Torch/Torchvision are not installed",
    )
    def test_torch_native_resize_scale_and_variable_image_sizes(self):
        import torch

        from torchvision.transforms import v2 as transforms

        processor = transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Resize((8, 8), antialias=False),
        ])
        transform = TorchImageBatchTransform(processor=processor)
        images = [Image.new("RGB", (20, 10), "white"), Image.new("L", (5, 9), 255)]
        with self.assertRaises(ValueError):
            transform([])
        batch = transform(images)
        self.assertIsInstance(batch, torch.Tensor)
        self.assertEqual(tuple(batch.shape), (2, 8, 8, 3))
        self.assertEqual(batch.dtype, torch.float32)
        torch.testing.assert_close(batch, torch.ones_like(batch))
        with self.assertRaises(ValueError):
            TorchImageBatchTransform(processor=transforms.Compose([
                transforms.ToImage(), transforms.ToDtype(torch.float32),
            ]))(images[:1])

    @unittest.skipUnless(importlib.util.find_spec("keras"), "Keras is not installed")
    def test_keras_native_composition_and_input_preserve_tensor(self):
        import keras

        processor = keras.Sequential([
            keras.layers.Resizing(8, 8, data_format="channels_last"),
            keras.layers.Rescaling(1.0 / 255),
        ])
        transform = KerasImageBatchTransform(processor=processor)
        images = [Image.new("RGB", (20, 10), "white"), Image.new("L", (5, 9), 255)]
        with self.assertRaises(ValueError):
            transform([])
        batch = transform(images)
        self.assertNotIsInstance(batch, np.ndarray)
        self.assertEqual(tuple(batch.shape), (2, 8, 8, 3))
        self.assertIs(KerasImageInput()(batch), batch)
        np.testing.assert_allclose(keras.ops.convert_to_numpy(batch), 1)
        with self.assertRaises(ValueError):
            KerasImageBatchTransform(processor=lambda image: image + 1)(images[:1])


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
    "Torch/Torchvision are not installed",
)
class TestRegionDecoder(unittest.TestCase):
    def test_native_region_geometry_scores_and_gradients(self):
        import torch

        anchors = [[1, 1]] * 5
        logits = torch.zeros((2, 125, 2, 3), requires_grad=True)
        predictions = make_torch_decoder(anchors)(logits)
        expected_boxes = np.array(
            [
                [column / 3, row / 2, (column + 1) / 3, (row + 1) / 2]
                for row in range(2)
                for column in range(3)
                for _ in range(5)
            ]
        )
        self.assertEqual(tuple(predictions.shape), (2, 30, 24))
        np.testing.assert_allclose(
            predictions.detach().numpy()[0, :, :4], expected_boxes, atol=1e-6
        )
        np.testing.assert_allclose(
            predictions.detach().numpy()[..., 4:], 0.025, atol=1e-6
        )
        predictions.sum().backward()
        self.assertIsNotNone(logits.grad)

    def test_dense_conversion_preserves_all_candidates_until_explicit_postprocessing(
        self,
    ):
        import torch

        logits = torch.full((1, 125, 1, 1), -20.0)
        logits[0, :4, 0, 0] = 0
        logits[0, 4, 0, 0] = 10
        logits[0, 5:7, 0, 0] = torch.tensor(np.log([0.6, 0.4]))
        images = [Image.new("RGB", (100, 80))]
        names = {i: str(i) for i in range(20)}
        dense = make_torch_decoder([[1, 1]] * 5)(logits)
        hook = DenseDetectionOutput()
        result = hook(images, dense, names=names, threshold=0.25)
        self.assertEqual(len(result[0]), 100)
        self.assertEqual(result[0].labels[:2], ["0", "1"])
        filtered = result[0].transform(post.threshold(0.25)).keep(["1"])
        self.assertEqual(filtered.labels, ["1"])
        for anchor in (0, 1):
            offset = anchor * 25
            logits[0, offset : offset + 4, 0, 0] = 0
            logits[0, offset + 4 : offset + 6, 0, 0] = 10
        dense = make_torch_decoder([[3, 1], [1.1, 1], [1, 1], [1, 1], [1, 1]])(logits)
        result = hook([Image.new("RGB", (100, 100))], dense, names=names, threshold=0.5)
        self.assertEqual(len(result[0]), 100)
        np.testing.assert_allclose(result[0].boxes[0], [-100, 0, 200, 100], atol=1e-4)
        processed = result[0].transform(post.threshold(0.5), post.nms(0.5), post.clip())
        self.assertEqual(len(processed), 2)
        np.testing.assert_allclose(processed.boxes, [[0, 0, 100, 100]] * 2)

    def test_invalid_anchors_are_rejected_by_the_native_head(self):

        for anchors in ([], [[1, 2]], [[1, 2]] * 4, [[0, 1]] * 5, [[np.inf, 1]] * 5):
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                make_torch_decoder(anchors)


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
    "Torch/Torchvision are not installed",
)
class TestNativeTorch(unittest.TestCase):
    def test_real_forward_checkpoint_and_raw_identity(self):
        import torch

        detector = models.load('torch/tiny-yolov2-voc', image_size=32)
        self.assertIsInstance(detector.model, torch.nn.Module)
        self.assertEqual(
            sum(
                isinstance(layer, torch.nn.Conv2d) for layer in detector.model.modules()
            ),
            9,
        )
        image = Image.new("RGB", (60, 40))
        raw = detector.predict(image, native=True, verbose=False)
        self.assertEqual(tuple(raw.shape), (1, 5, 24))
        self.assertFalse(raw.requires_grad)
        with patch.object(detector.model, "forward", return_value=raw):
            with patch.object(
                detector.output_hook,
                "format",
                side_effect=AssertionError("native decoded"),
            ):
                self.assertIs(detector.predict(image, native=True, verbose=False), raw)
            managed = detector.predict(
                [image, image], batch=1, threshold=1, verbose=False
            )
            self.assertEqual(len(managed), 2)
            self.assertEqual(managed.total_objects, 200)
        with tempfile.TemporaryDirectory() as directory:
            path = files.path(directory) / "model.pt"
            torch.save(detector.model.state_dict(), path)
            loaded = models.load('torch/tiny-yolov2-voc', weights=path, model_class_names=detector.names, image_size=32)
            torch.testing.assert_close(
                loaded.predict(image, native=True, verbose=False), raw
            )
        for size in (0, 16, 33, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                models.load('torch/tiny-yolov2-voc', image_size=size)


@unittest.skipUnless(
    importlib.util.find_spec("keras") and importlib.util.find_spec("torch")
    and importlib.util.find_spec("torchvision"),
    "Keras/Torch/Torchvision are not installed",
)
class TestNativeKeras(unittest.TestCase):
    def test_native_decode_matches_torch_on_dynamic_spatial_shapes(self):
        import keras
        import torch
        from klygo.models.detection.detectors.keras_tiny_yolov2 import TinyYOLOV2

        anchors = [[1, 1]] * 5
        model = TinyYOLOV2(anchors)
        model.model = keras.layers.Identity()
        native = make_torch_decoder(anchors)
        for shape in ((2, 125, 2, 3), (1, 125, 1, 1)):
            logits = np.random.default_rng(7).normal(size=shape).astype(np.float32)
            expected = native(torch.from_numpy(logits)).detach().numpy()
            inputs = keras.ops.convert_to_tensor(logits.transpose(0, 2, 3, 1))
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(model(inputs)), expected, atol=1e-6,
            )

    def test_real_network_matches_torch_after_weight_transfer_and_reload(self):
        import keras
        import torch


        native = models.load('torch/tiny-yolov2-voc', image_size=32)
        detector = models.load('keras/tiny-yolov2-voc', image_size=32)
        self.assertIsInstance(detector.model, keras.Model)
        convolutions = [
            layer
            for layer in native.model.modules()
            if isinstance(layer, torch.nn.Conv2d)
        ]
        normalizations = [
            layer
            for layer in native.model.modules()
            if isinstance(layer, torch.nn.BatchNorm2d)
        ]
        for index, conv in enumerate(convolutions):
            weights = [conv.weight.detach().numpy().transpose(2, 3, 1, 0)]
            if index == 8:
                weights.append(conv.bias.detach().numpy())
                detector.model.model.get_layer("region_logits").set_weights(weights)
            else:
                detector.model.model.get_layer(f"conv_{index}").set_weights(weights)
                bn = normalizations[index]
                detector.model.model.get_layer(f"bn_{index}").set_weights(
                    [
                        bn.weight.detach().numpy(),
                        bn.bias.detach().numpy(),
                        bn.running_mean.numpy(),
                        bn.running_var.numpy(),
                    ]
                )
        image = Image.fromarray(
            np.random.default_rng(42).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        )
        expected = native.predict(image, native=True, verbose=False).numpy()
        raw = detector.predict(image, native=True, verbose=False)
        self.assertEqual(tuple(raw.shape), (1, 5, 24))
        np.testing.assert_allclose(keras.ops.convert_to_numpy(raw), expected, atol=1e-5)
        self.assertEqual(
            detector.predict(image, threshold=1, verbose=False).total_objects, 100
        )
        with (
            patch.object(detector.model, "forward", return_value=raw),
            patch.object(
                detector.output_hook,
                "format",
                side_effect=AssertionError("native decoded"),
            ),
        ):
            self.assertIs(detector.predict(image, native=True, verbose=False), raw)
        with tempfile.TemporaryDirectory() as directory:
            path = files.path(directory) / "model.weights.h5"
            detector.model.save_weights(path)
            loaded = models.load('keras/tiny-yolov2-voc', weights=path, model_class_names=detector.names, image_size=32)
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(
                    loaded.predict(image, native=True, verbose=False)
                ),
                expected,
                atol=1e-5,
            )
        with tempfile.TemporaryDirectory() as directory:
            path = files.path(directory) / "model.keras"
            detector.model.save(path)
            restored = keras.models.load_model(path)
            inputs = detector.input_hook(detector.transform_hook([image]))
            np.testing.assert_allclose(
                keras.ops.convert_to_numpy(restored(inputs, training=False)),
                expected,
                atol=1e-5,
            )
        keras.backend.clear_session()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is not installed")
class TestFlorence2(unittest.TestCase):
    def test_native_generation_task_parsing_and_device_map(self):
        import torch

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.generate = Mock(
                    return_value=SimpleNamespace(
                        sequences=torch.ones((2, 3), dtype=torch.long)
                    )
                )

        native = Model()
        native.to = Mock(side_effect=AssertionError("device_map owns placement"))
        loader = Mock(return_value=native)
        processor = SimpleNamespace(
            batch_decode=Mock(return_value=["boxes", "boxes"]),
            post_process_generation=Mock(
                side_effect=lambda text, task, image_size: {
                    task: {"bboxes": [[1, 2, 10, 15]], "labels": ["cat"]}
                }
            ),
        )

        class Processor:
            def __call__(self, **kwargs):
                self.seen = kwargs
                return {
                    "input_ids": torch.ones(
                        (len(kwargs["images"]), 2), dtype=torch.long
                    ),
                    "pixel_values": torch.ones((len(kwargs["images"]), 3, 4, 4)),
                }

            batch_decode = processor.batch_decode
            post_process_generation = processor.post_process_generation

        processor_instance = Processor()
        dependencies = {
            "transformers": SimpleNamespace(
                AutoProcessor=SimpleNamespace(
                    from_pretrained=Mock(return_value=processor_instance)
                ),
                Florence2ForConditionalGeneration=SimpleNamespace(
                    from_pretrained=loader
                ),
            )
        }
        images = [Image.new("RGB", (40, 20)), Image.new("RGB", (20, 40))]
        with patch.dict("sys.modules", dependencies):
            detector = models.load("huggingface/florence-2-base", dtype="float16", device_map="auto")
            native.to.assert_not_called()
            raw = detector.predict(images, native=True, batch=len(images), verbose=False)
            self.assertIs(raw, native.generate.return_value)
            with patch.object(detector, "forward", wraps=detector.forward) as forward:
                bypass = detector.predict(images, raw=True, verbose=False)
            self.assertIs(forward.call_args.kwargs["images"], images)
            self.assertTrue(forward.call_args.kwargs["native"])
            self.assertIs(bypass, native.generate.return_value)
            processor.batch_decode.assert_not_called()
            processor.post_process_generation.assert_not_called()

            original_output = native.generate.return_value
            tokens = torch.ones((2, 3), dtype=torch.long)
            native.generate.return_value = tokens
            raw_caption = detector.predict(
                images, prompt="<CAPTION>", native=True, batch=len(images), verbose=False
            )
            self.assertIs(raw_caption, tokens)
            self.assertEqual(processor_instance.seen["text"], ["<CAPTION>"] * 2)
            processor.batch_decode.assert_not_called()
            processor.post_process_generation.assert_not_called()
            native.generate.return_value = original_output

            result = detector.predict(images, prompt=None, batch=2, verbose=False)
            self.assertEqual([frame.labels for frame in result], [["cat"], ["cat"]])
            self.assertFalse(result[0].metadata["confidence_available"])
            self.assertEqual(
                processor.post_process_generation.call_args_list[0].kwargs[
                    "image_size"
                ],
                (40, 20),
            )
            self.assertEqual(
                processor.post_process_generation.call_args_list[1].kwargs[
                    "image_size"
                ],
                (20, 40),
            )
            detector.predict(
                images,
                batch=2,
                prompt={"task": "<CAPTION_TO_PHRASE_GROUNDING>", "text": "a cat"},
                max_new_tokens=20,
                verbose=False,
            )
            self.assertEqual(
                processor_instance.seen["text"],
                ["<CAPTION_TO_PHRASE_GROUNDING>a cat"] * 2,
            )
            detector.predict(images, batch=2, verbose=False)
            self.assertEqual(
                processor_instance.seen["text"],
                ["<CAPTION_TO_PHRASE_GROUNDING>a cat"] * 2,
            )
            self.assertEqual(native.generate.call_args.kwargs["max_new_tokens"], 20)
            self.assertEqual(
                native.generate.call_args.kwargs["input_ids"].dtype, torch.long
            )
            with self.assertRaises(ValueError):
                detector.predict(images, prompt="<CAPTION>", verbose=False)
            with self.assertRaises(ValueError):
                detector.predict(
                    images, prompt="<CAPTION_TO_PHRASE_GROUNDING>", verbose=False
                )
        loader.assert_called_once_with(
            "florence-community/Florence-2-base", dtype="float16", device_map="auto"
        )
