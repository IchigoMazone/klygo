"""Unit tests for framework-neutral detection functional primitives and hooks."""

from types import SimpleNamespace
from contextlib import contextmanager
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from klygo import postprocessing as post
from klygo.models.detection.base import Detector
from klygo.models.detection.functional import (
    clip_boxes,
    convert_boxes,
    dequantize_boxes,
    filter_scores,
    normalize_prompt,
    resolve_labels,
    scale_boxes,
    validate_boxes,
)
from klygo.models.detection.hooks import (
    ClassPrompt,
    GroundingPrompt,
    InstructionPrompt,
    LocateAnythingPrompt,
    TaskPrompt,
    TextPrompt,
    BoxReferencePrompt,
)
from klygo.models.detection.hooks import (
    ProcessorTransform,
    TorchvisionTransform,
    TorchvisionInput,
    Detectron2Transform,
    MMDetectionTransform,
    Detectron2Input,
    MMDetectionInput,
    TFDetectionInput,
    TFDetectionTransform,
    PaddleDetectionInput,
    PaddleDetectionTransform,
    KerasImageTransform,
    KerasImageInput,
)
from klygo.models.detection.hooks import (
    ConcatenatedDetectionOutput,
    DetectionOutput,
    Detectron2Output,
    GroundedDetectionOutput,
    KerasDetectionOutput,
    MMDetectionOutput,
    ScorelessDetectionOutput,
    TFDetectionOutput,
    UltralyticsDetectionOutput,
)
from klygo.models.detection.results import build_detections


class TestFunctionalPrimitives(unittest.TestCase):
    def test_convert_and_scale_and_clip_boxes(self):
        yxyx = np.array([[0.1, 0.2, 0.5, 0.8]], dtype=np.float64)
        xyxy = convert_boxes(yxyx, src_format="yxyx", dst_format="xyxy")
        np.testing.assert_allclose(xyxy, [[0.2, 0.1, 0.8, 0.5]])
        px = scale_boxes(xyxy, (100, 200), normalized=True)
        np.testing.assert_allclose(px, [[20.0, 20.0, 80.0, 100.0]])
        clipped = clip_boxes([[-10, -5, 120, 250]], (100, 200))
        np.testing.assert_allclose(clipped, [[0.0, 0.0, 100.0, 200.0]])

    def test_dequantize_and_validate_and_filter_scores(self):
        px = dequantize_boxes([[100, 200, 500, 800]], (100, 200), bins=1000)
        np.testing.assert_allclose(px, [[10.0, 40.0, 50.0, 160.0]])
        boxes, scores, cids, labels = validate_boxes(
            [[0, 0, 10, 10], [5, 5, 5, 10]],
            [0.9, 0.8],
            [0, 1],
            ["cat", "dog"],
        )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(labels, ["cat"])
        boxes2, scores2, _, _ = filter_scores([[0, 0, 10, 10]], None)
        self.assertIsNone(scores2)
        self.assertEqual(len(boxes2), 1)

    def test_normalize_prompt_and_resolve_labels(self):
        self.assertEqual(normalize_prompt(" cat "), ["cat"])
        labels, cids = resolve_labels([0, "dog"], names={0: "cat", 1: "dog"})
        self.assertEqual(labels, ["cat", "dog"])
        self.assertEqual(cids, [0, 1])


class TestPromptHooks(unittest.TestCase):
    def test_locate_anything_normalizes_labels_and_rejects_control_tokens(self):
        hook = LocateAnythingPrompt()
        self.assertEqual(hook([" DOG. ", "Cat", "dog"]), ["dog", "cat"])
        self.assertEqual(
            hook.format("dog"),
            "Locate all the instances that matches the following description: dog.",
        )
        for prompt in (None, [], "<box>"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                hook(prompt)

    def test_prepare_returns_prompt_only_names_before_model_prompt(self):
        prompt = " DOG. cat, dog "
        names = {0: "dog", 1: "cat"}
        self.assertEqual(TextPrompt().prepare(prompt), (names, ["dog", "cat"]))
        self.assertEqual(GroundingPrompt().prepare(prompt), (names, "dog . cat."))
        self.assertEqual(LocateAnythingPrompt().prepare(prompt), (names, ["dog", "cat"]))
        self.assertEqual(TextPrompt(allow_none=True).prepare(None), ({}, None))
        for hook in (TextPrompt(), GroundingPrompt(), LocateAnythingPrompt()):
            with self.subTest(hook=type(hook).__name__), self.assertRaises(ValueError):
                hook.prepare(None)
            with self.subTest(hook=type(hook).__name__), self.assertRaises(ValueError):
                hook.prepare([])
        with self.assertRaises(ValueError):
            LocateAnythingPrompt().prepare("<box>")

    def test_closed_set_prepare_preserves_sparse_ids_and_fixed_vocabulary(self):
        original = {1: "Person", 7: "Car"}
        hook = ClassPrompt(case_sensitive=False)
        self.assertEqual(hook.prepare("CAR", names=original), ({7: "Car"}, [7]))
        self.assertEqual(hook.prepare(7, names=original), ({7: "Car"}, [7]))
        self.assertEqual(hook.prepare(None, names=original), (original, None))
        self.assertEqual(original, {1: "Person", 7: "Car"})
        with self.assertRaises(ValueError):
            hook.prepare("dog", names=original)

    def test_text_prepare_uses_the_same_normalization_policy_as_call(self):
        for deduplicate in (False, True):
            hook = TextPrompt(deduplicate=deduplicate)
            labels = hook(["Cat", "Cat"])
            self.assertEqual(hook.prepare(["Cat", "Cat"]), (dict(enumerate(labels)), labels))
        defaults = {2: "Car", 7: "Person"}
        self.assertEqual(
            TextPrompt(allow_none=True).prepare(None, names=defaults),
            (defaults, ["Car", "Person"]),
        )

    def test_label_normalization_is_stable_with_spaces_dots_and_uppercase(self):
        prompt = [" CAT . .\t", "cat", "DOG . ", "traffic light . \t"]
        expected = ["cat", "dog", "traffic light"]
        for hook in (ClassPrompt(), TextPrompt(), GroundingPrompt(), LocateAnythingPrompt()):
            with self.subTest(hook=type(hook).__name__):
                normalized = hook.normalize(prompt)
                self.assertEqual(normalized, expected)
                self.assertEqual(hook.normalize(normalized), expected)
        self.assertEqual(
            GroundingPrompt().prepare(prompt),
            ({0: "cat", 1: "dog", 2: "traffic light"}, "cat . dog . traffic light."),
        )
        original = {2: "Car", 5: "traffic light"}
        self.assertEqual(ClassPrompt().prepare(" CAR . ", names=original), ({2: "Car"}, [2]))
        with self.assertRaises(ValueError):
            ClassPrompt(case_sensitive=True).prepare("car", names=original)

    def test_class_prompt(self):
        hook = ClassPrompt(case_sensitive=False)
        names = {0: "Person", 1: "Car"}
        self.assertIsNone(hook(None, names=names))
        self.assertEqual(hook(["person", 1], names=names), [0, 1])
        with self.assertRaises(ValueError):
            hook("unknown", names=names)

    def test_text_and_grounding_and_task_and_visual_and_instruction_prompts(self):
        self.assertEqual(TextPrompt()(["cat", "dog"]), ["cat", "dog"])
        self.assertEqual(GroundingPrompt()(["cat", "dog"]), "cat . dog.")
        self.assertEqual(TaskPrompt()(None), ("<OD>", None))
        self.assertEqual(TaskPrompt()(("<OD>", "cat")), ("<OD>", "cat"))
        img = Image.new("RGB", (50, 50))
        ref_imgs, ref_boxes = BoxReferencePrompt()(
            {"image": img, "boxes": [[1, 2, 10, 20]]}
        )
        self.assertEqual(len(ref_imgs), 1)
        self.assertEqual(ref_boxes, [[[1.0, 2.0, 10.0, 20.0]]])
        with self.assertRaises(ValueError):
            BoxReferencePrompt()({"image": img, "boxes": [[1, 2, 60, 20]]})
        self.assertEqual(InstructionPrompt(default="Find.")(None), "Find.")


class TestKerasImageInputContext(unittest.TestCase):
    def test_engine_context_restores_gradients_and_uses_current_device(self):
        import torch

        model = torch.nn.Linear(2, 2)
        entered = []

        @contextmanager
        def device_scope(device):
            entered.append(device)
            yield

        hook = KerasImageInput()
        for engine in ("torch", "tensorflow", "jax"):
            keras = SimpleNamespace(
                backend=SimpleNamespace(backend=lambda: engine), device=device_scope
            )
            with patch.dict("sys.modules", {"keras": keras}), torch.enable_grad():
                with hook.inference_context(model):
                    self.assertEqual(torch.is_grad_enabled(), engine != "torch")
                self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(entered, ["cpu"])


    def test_tensorflow_context_uses_native_variable_device(self):
        entered = []
        @contextmanager
        def device_scope(device):
            entered.append(device)
            yield
        model = SimpleNamespace(variables=[SimpleNamespace(value=SimpleNamespace(device="/GPU:1"))])
        keras = SimpleNamespace(backend=SimpleNamespace(backend=lambda: "tensorflow"), device=device_scope)
        with patch.dict("sys.modules", {"keras": keras}):
            with KerasImageInput().inference_context(model):
                self.assertEqual(entered, ["/GPU:1"])


class TestTransformHooks(unittest.TestCase):
    def test_processor_preserves_native_signature_result_and_errors(self):
        from unittest.mock import Mock

        images, output = object(), object()
        processor = Mock(return_value=output)
        hook = ProcessorTransform(processor=processor)
        self.assertIs(hook(images, text=["cat"], return_tensors="pt"), output)
        processor.assert_called_once_with(images, text=["cat"], return_tensors="pt")
        processor.side_effect = RuntimeError("native processor failed")
        with self.assertRaisesRegex(RuntimeError, "native processor failed"):
            hook(images)
        with self.assertRaises(TypeError):
            ProcessorTransform(processor=[])

    def test_torchvision_accepts_single_or_composed_image_processor(self):
        import torch

        def to_tensor(image):
            return torch.from_numpy(np.array(image).transpose(2, 0, 1)).float() / 255

        class Compose:
            def __init__(self, steps):
                self.steps = steps

            def __call__(self, value):
                for step in self.steps:
                    value = step(value)
                return value

        image = Image.new("L", (4, 2), 255)
        model = torch.nn.Linear(1, 1).double()
        for processor in (to_tensor, Compose([lambda image: image.copy(), to_tensor])):
            with self.subTest(processor=processor):
                transform = TorchvisionTransform(processor=processor)
                tensors = transform([image])
                self.assertEqual(tensors[0].shape, (3, 2, 4))
                self.assertTrue(torch.all(tensors[0] == 1))
                moved = TorchvisionInput()(tensors, model=model)
                self.assertEqual(moved[0].dtype, torch.float64)
                self.assertEqual(moved[0].device, next(model.parameters()).device)
                self.assertEqual(tensors[0].dtype, torch.float32)

    def test_detectron2_callable_processor_preserves_input_and_original_size(self):
        original = np.full((4, 6, 3), 255, dtype=np.uint8)

        def processor(pixels):
            pixels[0, 0] = 0
            return pixels[:2, :3]

        records = Detectron2Transform(processor=processor, input_format="RGB")(
            [original]
        )
        self.assertEqual(records[0]["image"].shape, (3, 2, 3))
        self.assertEqual((records[0]["width"], records[0]["height"]), (6, 4))
        np.testing.assert_array_equal(original, 255)
        with self.assertRaises(ValueError):
            Detectron2Transform(processor=processor, input_format="XYZ")
        with self.assertRaises(TypeError):
            Detectron2Transform(processor=None)


class TestAdditionalInputs(unittest.TestCase):
    def test_keras_resize_preserves_pixels_and_restores_original_coordinates(self):
        import importlib.util

        if importlib.util.find_spec("keras") is None:
            self.skipTest("Keras is not installed")
        import keras

        processor = keras.Sequential([
            keras.layers.Resizing(32, 64, data_format="channels_last"),
            keras.layers.Rescaling(0.5),
        ])
        transform = KerasImageTransform((32, 64), processor=processor)
        self.assertIs(transform.processor, processor)
        inputs = KerasImageInput()([Image.new("RGB", (100, 50), "white")])
        prepared = transform(inputs)
        self.assertEqual(tuple(prepared.shape), (1, 32, 64, 3))
        np.testing.assert_allclose(keras.ops.convert_to_numpy(prepared), 127.5)
        records = KerasDetectionOutput().format(
            {
                "boxes": np.array([[[16, 8, 48, 24]]]),
                "confidence": np.array([[0.9]]),
                "classes": np.array([[0]]),
            },
            image_sizes=[(100, 50)],
            image_converter=transform,
            names={0: "person"},
        )
        np.testing.assert_allclose(records[0]["boxes"], [[25, 12.5, 75, 37.5]])
        for size in ((0, 64), (32,), (32, 64, 3), (32.5, 64), (True, 64)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                KerasImageTransform(size, processor=processor)

    def test_detectron2_preserves_original_size_and_applies_color_and_resize(self):
        import torch

        augmentation = SimpleNamespace(
            get_transform=lambda image: SimpleNamespace(apply_image=lambda x: x[:1, :2])
        )
        model = torch.nn.Linear(1, 1).double()
        image = Image.new("RGB", (4, 3), (10, 20, 30))
        transform = Detectron2Transform(processor=augmentation)
        records = transform([image])
        item = Detectron2Input()(records, model=model)[0]
        self.assertEqual((item["height"], item["width"]), (3, 4))
        self.assertEqual(tuple(item["image"].shape), (3, 1, 2))
        self.assertEqual(item["image"].dtype, torch.float64)
        self.assertEqual(item["image"][:, 0, 0].tolist(), [30, 20, 10])

    def test_mmdetection_runs_pipeline_once_and_preserves_sample_objects(self):
        calls = []
        sample = object()

        def pipeline(data):
            calls.append(data)
            return {"inputs": data["img"], "data_samples": sample}

        transform = MMDetectionTransform(processor=pipeline)
        records = transform(
            [Image.new("RGB", (2, 3), (1, 2, 3))], text=["cat"], custom_entities=True
        )
        batch = MMDetectionInput()(records)
        self.assertIs(batch["data_samples"][0], sample)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["img"][0, 0].tolist(), [3, 2, 1])
        self.assertEqual(calls[0]["text"], ["cat"])
        self.assertTrue(calls[0]["custom_entities"])
        with self.assertRaisesRegex(ValueError, "discarded"):
            MMDetectionTransform(processor=lambda data: None)(
                [Image.new("RGB", (2, 3))]
            )

    def test_paddle_pads_mixed_sizes_without_changing_scale_factors(self):
        def preprocess(image):
            return image.transpose(2, 0, 1), {
                "im_shape": image.shape[:2],
                "scale_factor": [0.5, 0.75],
            }

        batch = PaddleDetectionTransform(preprocess=preprocess)(
            [Image.new("RGB", (4, 2), "white"), Image.new("RGB", (2, 4), "white")]
        )
        self.assertEqual(batch["image"].shape, (2, 3, 4, 4))
        self.assertEqual(batch["image"].dtype, np.float32)
        self.assertTrue(np.all(batch["image"][0, :, 2:] == 0))
        np.testing.assert_array_equal(batch["im_shape"], [[2, 4], [4, 2]])
        np.testing.assert_allclose(batch["scale_factor"], [[0.5, 0.75]] * 2)
        with self.assertRaises(ValueError):
            PaddleDetectionTransform(preprocess=preprocess)([])

    def test_paddle_native_pipelines_keep_batch_policy_and_current_model_place(self):
        samples_seen = []

        def sample_pipeline(sample):
            self.assertEqual(sample["im_shape"].dtype, np.float32)
            self.assertEqual(sample["scale_factor"].dtype, np.float32)
            # A native transform may write in place; the caller's RGB array must survive.
            sample["image"][0, 0] = 0
            sample["image"] = sample["image"].transpose(2, 0, 1)
            sample["scale_factor"] *= 0.5
            return sample

        def batch_pipeline(samples):
            samples_seen.append(samples)
            image = np.zeros((len(samples), 3, 16, 16), dtype=np.float32)
            for index, sample in enumerate(samples):
                _, height, width = sample["image"].shape
                image[index, :, :height, :width] = sample["image"]
            return {
                "image": image,
                "im_shape": np.stack([sample["im_shape"] for sample in samples]),
                "scale_factor": np.stack(
                    [sample["scale_factor"] for sample in samples]
                ),
            }

        tensor_calls = []
        paddle = SimpleNamespace(
            to_tensor=lambda value, place: tensor_calls.append(place) or value
        )
        parameter = SimpleNamespace(place="gpu:1")
        model = SimpleNamespace(parameters=lambda: [parameter])
        modules = {"paddle": paddle}
        first = np.full((2, 4, 3), 255, dtype=np.uint8)
        second = np.full((4, 2, 3), 255, dtype=np.uint8)
        with patch.dict("sys.modules", modules):
            transform = PaddleDetectionTransform(
                sample_pipeline=sample_pipeline, batch_pipeline=batch_pipeline
            )
            hook = PaddleDetectionInput()
            batch = transform([first, second])
            self.assertIs(transform.sample_pipeline, sample_pipeline)
            self.assertIs(transform.batch_pipeline, batch_pipeline)
            feeds = hook(batch, model=model)
            self.assertEqual(feeds["image"].shape, (2, 3, 16, 16))
            np.testing.assert_array_equal(feeds["im_shape"], [[2, 4], [4, 2]])
            np.testing.assert_array_equal(
                feeds["scale_factor"], [[0.5, 0.5], [0.5, 0.5]]
            )
            self.assertEqual(tensor_calls, ["gpu:1"] * 3)
            parameter.place = "cpu"
            hook(transform([first]), model=model)
            self.assertEqual(tensor_calls[-3:], ["cpu"] * 3)
        self.assertEqual(len(samples_seen), 2)
        self.assertTrue(np.all(first == 255))
        self.assertTrue(np.all(second == 255))

    def test_tensorflow_uses_spec_and_explicit_preprocessing(self):
        import importlib.util

        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("TensorFlow is not installed")
        import tensorflow as tf

        processor = tf.keras.Sequential([
            tf.keras.layers.Resizing(2, 3, data_format="channels_last"),
            tf.keras.layers.Rescaling(1.0 / 255),
        ])
        transform = TFDetectionTransform(processor=processor)
        self.assertIs(transform.processor, processor)
        hook = TFDetectionInput(
            spec=tf.TensorSpec((None, 2, 3, 3), tf.float32), input_name="images",
        )
        batch = transform([Image.new("RGB", (9, 5), "white"), Image.new("L", (3, 7), 255)])
        tensor = hook(batch)["images"]
        self.assertTrue(tf.is_tensor(tensor))
        self.assertEqual(tensor.device, batch.device)
        self.assertEqual(tensor.dtype, tf.float32)
        np.testing.assert_array_equal(tensor.numpy(), np.ones((2, 2, 3, 3)))
        native_image = tf.ones((2, 3, 3), dtype=tf.uint8)
        native_processor = Mock(side_effect=lambda image: image)
        TFDetectionTransform(processor=native_processor)([native_image])
        self.assertIs(native_processor.call_args.args[0], native_image)
        with self.assertRaises(ValueError):
            transform([])
        raw = TFDetectionTransform()([Image.new("RGB", (3, 2), "white")])
        self.assertEqual(raw.dtype, tf.uint8)
        np.testing.assert_array_equal(raw.numpy(), 255)
        with self.assertRaises((ValueError, tf.errors.InvalidArgumentError)):
            hook([Image.new("RGB", (4, 2))])


class TestOutputHooksAndScoreless(unittest.TestCase):
    def test_output_conversion_does_not_apply_filter_controls(self):
        images = [Image.new("RGB", (32, 32))]
        predictions = [
            {
                "boxes": [[-5, -5, 20, 20], [-5, -5, 20, 20]],
                "scores": [0.01, 0.9],
                "labels": [0, 1],
            }
        ]
        hook = DetectionOutput()
        result = hook(
            images,
            predictions,
            names={0: "cat", 1: "dog"},
            threshold=1,
            classes=[],
            iou=0,
            max_detections=0,
        )
        self.assertEqual(result[0].labels, ["cat", "dog"])
        np.testing.assert_allclose(result[0].scores, [0.01, 0.9])
        np.testing.assert_allclose(result[0].boxes, predictions[0]["boxes"])
        self.assertIs(hook(images, predictions, native=True), predictions)
        filtered = result[0].transform(post.threshold(0.5)).keep(["dog"])
        self.assertEqual(filtered.labels, ["dog"])

    def test_detection_and_grounded_and_scoreless_outputs(self):
        det_out = DetectionOutput().format(
            [{"boxes": [[1, 2, 10, 20]], "scores": [0.9], "labels": [0]}],
            names={0: "cat"},
        )
        self.assertEqual(det_out[0]["labels"], ["cat"])

        grd_out = GroundedDetectionOutput().format(
            [
                {
                    "boxes": [[1, 2, 10, 20], [2, 3, 8, 9]],
                    "scores": [0.8, 0.5],
                    "text_labels": ["cat", " "],
                }
            ],
        )
        self.assertEqual(grd_out[0]["labels"], ["cat"])

        sc_out = ScorelessDetectionOutput().format(
            {"<OD>": {"bboxes": [[1, 2, 10, 20]], "labels": ["cat"]}},
            task="<OD>",
        )
        self.assertIsNone(sc_out[0]["scores"])
        frames = build_detections([Image.new("RGB", (32, 32))], sc_out)
        self.assertFalse(frames[0].metadata["confidence_available"])
        # Thresholding scoreless detections must be a no-op
        filtered = frames[0].transform(post.threshold(0.95))
        self.assertEqual(len(filtered), 1)

    def test_ultralytics_tf_keras_d2_mmdet_paddle_outputs(self):
        # Ultralytics
        fake_boxes = SimpleNamespace(
            data=np.array([[1, 2, 10, 20, 0.9, 0]], dtype=np.float32)
        )

        # mimic len(boxes) == 1
        class BoxesObj:
            data = np.array([[1, 2, 10, 20, 0.9, 0]], dtype=np.float32)

            def __len__(self):
                return 1

        ultra = UltralyticsDetectionOutput().format(
            [SimpleNamespace(boxes=BoxesObj(), names={0: "person"})]
        )
        self.assertEqual(ultra[0]["labels"], ["person"])
        with self.assertRaises(ValueError):
            UltralyticsDetectionOutput().format(
                [SimpleNamespace(boxes=None, obb=object())]
            )

        # TFOD
        tf_out = TFDetectionOutput().format(
            {
                "detection_boxes": np.array([[[0.1, 0.2, 0.5, 0.8]]]),
                "detection_scores": np.array([[0.95]]),
                "detection_classes": np.array([[1]]),
                "num_detections": np.array([1]),
            },
            image_sizes=[(100, 200)],
            names={0: "person"},
        )
        np.testing.assert_allclose(tf_out[0]["boxes"], [[20.0, 20.0, 80.0, 100.0]])
        self.assertEqual(tf_out[0]["labels"], ["person"])

        # Keras
        keras_out = KerasDetectionOutput(box_format="yxyx").format(
            {
                "boxes": np.array([[[10, 20, 50, 80], [0, 0, 0, 0]]]),
                "confidence": np.array([[0.9, -1.0]]),
                "classes": np.array([[0, -1]]),
                "num_detections": np.array([2]),
            },
            names={0: "dog"},
        )
        np.testing.assert_allclose(keras_out[0]["boxes"], [[20.0, 10.0, 80.0, 50.0]])
        self.assertEqual(keras_out[0]["labels"], ["dog"])

        # Detectron2
        d2_out = Detectron2Output().format(
            [
                SimpleNamespace(
                    pred_boxes=SimpleNamespace(tensor=np.array([[1, 2, 10, 20]])),
                    scores=np.array([0.7]),
                    pred_classes=np.array([0]),
                )
            ],
            names={0: "cat"},
        )
        self.assertEqual(d2_out[0]["labels"], ["cat"])

        # MMDetection 3.x
        mm_out = MMDetectionOutput().format(
            [
                SimpleNamespace(
                    pred_instances=SimpleNamespace(
                        bboxes=SimpleNamespace(tensor=np.array([[1, 2, 10, 20]])),
                        scores=np.array([0.8]),
                        labels=np.array([0]),
                    )
                )
            ],
            names={0: "car"},
        )
        self.assertEqual(mm_out[0]["labels"], ["car"])

        # PaddleDetection
        pad_out = ConcatenatedDetectionOutput().format(
            (np.array([[0, 0.9, 1, 2, 10, 20]]), np.array([1, 0])),
            names={0: "bus"},
        )
        self.assertEqual(len(pad_out), 2)
        self.assertEqual(pad_out[0]["labels"], ["bus"])
        self.assertEqual(len(pad_out[1]["boxes"]), 0)


class TestNativeFailFast(unittest.TestCase):
    def test_native_and_packed_fails_before_source_io(self):
        class SpyDetector(Detector):
            called = False

            def forward(self, images, prompt=None, **kwargs):
                self.called = True
                return []

        det = SpyDetector()
        with self.assertRaisesRegex(
            ValueError, "packed=True requires a materialized managed result"
        ):
            det.predict("nonexistent_video.mp4", native=True, packed=True)
        self.assertFalse(det.called)


if __name__ == "__main__":
    unittest.main()
