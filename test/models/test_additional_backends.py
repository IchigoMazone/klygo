"""Backend contracts with deterministic local doubles and a real SavedModel."""

import importlib
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from klygo import files, models
from klygo.models.detection.results import Detections


class TorchDetector(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.kind = kind
        self.dataset_meta = {"classes": ["cat", "dog"]}
        self.cfg = object()
        self.seen = None
        self.last_output = None

    def forward(self, inputs):
        self.seen = inputs
        result = []
        count = len(inputs) if self.kind == "d2" else len(inputs["inputs"])
        for _ in range(count):
            if self.kind == "d2":
                instance = SimpleNamespace(
                    pred_boxes=SimpleNamespace(
                        tensor=torch.tensor([[1.0, 2.0, 8.0, 9.0]])
                    ),
                    scores=torch.tensor([0.9]),
                    pred_classes=torch.tensor([0]),
                )
                result.append({"instances": instance})
            else:
                instance = SimpleNamespace(
                    bboxes=torch.tensor([[1.0, 2.0, 8.0, 9.0]]),
                    scores=torch.tensor([0.9]),
                    labels=torch.tensor([0]),
                )
                result.append(SimpleNamespace(pred_instances=instance))
        self.last_output = result
        return result

    def test_step(self, inputs):
        return self(inputs)


class TestAdditionalBackends(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new("RGB", (20, 10), (10, 20, 30))] * 2

    def check_modes(self, detector, backend, label="cat"):
        managed = detector.predict(self.images, batch=2, prompt=label, verbose=False)
        self.assertIsInstance(managed, Detections)
        self.assertEqual([frame.labels for frame in managed], [[label], [label]])
        self.assertEqual(managed[0].image_size, (20, 10))
        self.assertIn(label, detector.names.values())
        original = dict(detector.names)
        native = detector.predict(self.images, native=True, batch=len(self.images), verbose=False)
        self.assertIs(native, backend.last_output)
        raw = detector.predict(self.images, raw=True, verbose=False)
        self.assertIs(raw, backend.last_output)
        other_id = next(cid for cid, name in original.items() if name != label)
        other = detector.predict(self.images, prompt=other_id, batch=2, verbose=False)
        self.assertEqual(detector.names, original)
        self.assertEqual(other[0].labels, [label])
        detector.predict(self.images, prompt=None, batch=2, verbose=False)
        self.assertEqual(detector.names, original)
        self.assertEqual(detector.names, original)
        with self.assertRaises(ValueError):
            detector.predict(self.images, prompt="unknown", verbose=False)

    def test_detectron2_load_pipeline_and_native_identity(self):
        backend = TorchDetector("d2")
        cfg = SimpleNamespace(
            MODEL=SimpleNamespace(DEVICE="cpu", WEIGHTS="", ROI_HEADS=SimpleNamespace(NUM_CLASSES=80)),
            INPUT=SimpleNamespace(MIN_SIZE_TEST=10, MAX_SIZE_TEST=20, FORMAT="BGR"),
            DATASETS=SimpleNamespace(TEST=("coco",)),
            merge_from_file=Mock(),
        )
        checkpointer = SimpleNamespace(load=Mock())
        augmentation = SimpleNamespace(
            get_transform=lambda image: SimpleNamespace(apply_image=lambda image: image)
        )
        zoo = SimpleNamespace(
            get_config_file=Mock(return_value="config.yaml"),
            get_checkpoint_url=Mock(return_value="weights.pkl"),
        )
        dependencies = {
            "detectron2": SimpleNamespace(model_zoo=zoo),
            "detectron2.checkpoint": SimpleNamespace(
                DetectionCheckpointer=lambda model: checkpointer
            ),
            "detectron2.config": SimpleNamespace(get_cfg=lambda: cfg),
            "detectron2.data": SimpleNamespace(
                MetadataCatalog=SimpleNamespace(
                    get=Mock(return_value=SimpleNamespace(thing_classes=["cat", "dog"]))
                ),
                transforms=SimpleNamespace(
                    ResizeShortestEdge=lambda *args: augmentation
                ),
            ),
            "detectron2.modeling": SimpleNamespace(build_model=lambda cfg: backend),
        }
        with patch.dict("sys.modules", dependencies):
            for device, requested, expected in (
                (None, None, torch.float32),
                ("cpu", None, torch.float32),
                ("cpu", "float16", torch.float16),
                ("cpu", "float64", torch.float64),
                ("cpu", torch.float32, torch.float32),
            ):
                with self.subTest(device=device, dtype=requested):
                    # Simulate a native config targeting unavailable CUDA;
                    # the explicit CPU request must reach the builder first.
                    cfg.MODEL.DEVICE = "cpu" if device is None else "cuda"
                    backend.float()
                    with patch.object(backend, "to", wraps=backend.to) as move:
                        detector = models.load(
                            "detectron2/faster-rcnn-r50-fpn",
                            device=device,
                            dtype=requested,
                        )
                        move.assert_called_once_with(device=device, dtype=requested if requested is None else expected)
                        self.assertEqual(cfg.MODEL.DEVICE, "cpu")
                        self.assertEqual(next(backend.parameters()).dtype, expected)
                        self.assertEqual(detector.metadata.model.dtype, requested)
                        self.assertFalse(backend.training)
                        self.assertEqual(detector.names, {0: "cat", 1: "dog"})
                        self.check_modes(detector, backend)
                        self.assertEqual(backend.seen[0]["image"].dtype, expected)
                        self.assertEqual(backend.seen[0]["image"][:, 0, 0].tolist(), [30, 20, 10])
            checkpoint_lookups = zoo.get_checkpoint_url.call_count
            custom = models.load(
                "detectron2/faster-rcnn-r50-fpn", device="cpu", weights=files.path("custom.pth"),
                model_config="config.yaml", class_names={0: "cat", 1: "dog"}
            )
            self.assertEqual(zoo.get_checkpoint_url.call_count, checkpoint_lookups)
            checkpointer.load.assert_called_with("custom.pth")
            self.check_modes(custom, backend)
            with self.assertRaises(AttributeError):
                models.load("detectron2/faster-rcnn-r50-fpn", device="cpu", dtype="not-a-dtype")
            with self.assertRaises(ValueError):
                models.load("detectron2/faster-rcnn-r50-fpn", device_map="auto")
        self.assertEqual(
            {call.args for call in checkpointer.load.call_args_list},
            {("weights.pkl",), ("custom.pth",)},
        )
        catalog = dependencies["detectron2.data"].MetadataCatalog.get
        self.assertTrue(catalog.called)
        self.assertTrue(all(call.args == ("coco",) for call in catalog.call_args_list))
        cfg.merge_from_file.assert_called_with("config.yaml")
        self.assertTrue(all(
            call.args == ("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml",)
            for call in zoo.get_config_file.call_args_list
        ))

    def test_mmdetection_uses_test_step_and_does_not_mutate_config(self):
        backend = TorchDetector("mm")
        config = [{"type": "mmdet.InferencerLoader"}, {"type": "PackDetInputs"}]
        pipelines = []

        def compose(steps):
            pipelines.append(steps)
            return lambda data: {"inputs": data["img"], "data_samples": object()}

        loader = Mock(return_value=SimpleNamespace(model=backend))
        dependencies = {
            "mmcv": SimpleNamespace(),
            "mmcv.transforms": SimpleNamespace(Compose=compose),
            "mmdet": SimpleNamespace(),
            "mmdet.apis": SimpleNamespace(DetInferencer=loader),
            "mmdet.utils": SimpleNamespace(get_test_pipeline_cfg=lambda cfg: config),
        }
        with patch.dict("sys.modules", dependencies), tempfile.TemporaryDirectory() as directory:
            path = files.join(directory, "model.json")
            models.export("mmdet/rtmdet-tiny", path)
            definition = models.configure("model.py", metadata=files.load(path, verbose=False))
            detector = models.load(definition, weights=files.path("weights.pth"))
            self.check_modes(detector, backend)
        loader.assert_called_once_with(
            model="model.py", weights="weights.pth", device=None, show_progress=False
        )
        self.assertEqual(config[0]["type"], "mmdet.InferencerLoader")
        self.assertEqual(pipelines[0][0]["type"], "mmdet.LoadImageFromNDArray")

    def test_mmdetection_accepts_an_already_built_processor(self):
        backend = TorchDetector("mm")
        calls = []

        def processor(data):
            calls.append(data)
            return {"inputs": data["img"], "data_samples": object()}

        compose = Mock(
            side_effect=AssertionError("Do not compose an existing processor")
        )
        dependencies = {
            "mmcv.transforms": SimpleNamespace(Compose=compose),
            "mmdet.apis": SimpleNamespace(
                DetInferencer=lambda **kwargs: SimpleNamespace(model=backend)
            ),
            "mmdet.utils": SimpleNamespace(get_test_pipeline_cfg=Mock()),
        }
        with patch.dict("sys.modules", dependencies):
            detector = models.load('mmdet/rtmdet-tiny', model_pipeline=processor)
            self.check_modes(detector, backend)
        compose.assert_not_called()
        self.assertIs(detector.transform_hook.processor, processor)
        self.assertGreater(len(calls), 0)

    def test_paddle_builds_real_model_zoo_entry_and_preserves_native_output(self):
        from contextlib import nullcontext

        class Backend:
            last_output = None
            seen = None

            def to(self, *, dtype=None):
                self.dtype = dtype
                return self

            def eval(self):
                return self

            def parameters(self):
                return [SimpleNamespace(place="cpu")]

            def __call__(self, feeds):
                self.seen = feeds
                self.last_output = {
                    "bbox": np.array([[0, 0.9, 1, 2, 8, 9]] * len(feeds["image"])),
                    "bbox_num": np.ones(len(feeds["image"]), dtype=np.int32),
                }
                return self.last_output

        backend = Backend()
        zoo = SimpleNamespace(
            get_config_file=Mock(return_value="ppyoloe.yml"),
            get_model=Mock(return_value=backend),
        )
        config = {
            "TestReader": {
                "sample_transforms": [{"Decode": {}}, {"Permute": {}}],
                "batch_transforms": [{"PadBatch": {"pad_to_stride": 16}}],
                "collate_batch": False,
            }
        }

        def permute(sample):
            return {**sample, "image": sample["image"].transpose(2, 0, 1)}

        def batch(samples):
            return {
                name: np.stack([sample[name] for sample in samples])
                for name in ("image", "im_shape", "scale_factor")
            }

        compose = Mock(return_value=permute)
        batch_compose = Mock(return_value=batch)
        dependencies = {
            "paddle": SimpleNamespace(
                set_device=Mock(),
                no_grad=nullcontext,
                to_tensor=lambda value, place: value,
            ),
            "ppdet": SimpleNamespace(model_zoo=zoo),
            "ppdet.core.workspace": SimpleNamespace(load_config=lambda path: config, create=Mock(return_value=backend)),
            "ppdet.data.reader": SimpleNamespace(
                Compose=compose,
                BatchCompose=batch_compose,
            ),
            "ppdet.utils.checkpoint": SimpleNamespace(load_weight=Mock()),
        }
        with patch.dict("sys.modules", dependencies):
            detector = models.load('paddledetection/ppyoloe-plus-s-coco')
            self.check_modes(detector, backend, label="person")
        zoo.get_model.assert_called_once_with(
            "ppyoloe/ppyoloe_plus_crn_s_80e_coco", pretrained=True
        )
        compose.assert_called_once_with([{"Permute": {}}], num_classes=80)
        batch_compose.assert_called_once_with(
            [{"PadBatch": {"pad_to_stride": 16}}], num_classes=80, collate_batch=False
        )
        self.assertIs(detector.transform_hook.sample_pipeline, permute)
        self.assertIs(detector.transform_hook.batch_pipeline, batch)
        self.assertEqual(config["TestReader"]["sample_transforms"][0], {"Decode": {}})
        self.assertEqual(backend.seen["image"].shape, (2, 3, 10, 20))
        np.testing.assert_array_equal(backend.seen["scale_factor"], [[1, 1], [1, 1]])

    def test_real_tensorflow_saved_model_both_modes_without_hook_threshold(self):
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("TensorFlow is not installed")
        import tensorflow as tf

        class LocalModel(tf.Module):
            @tf.function(
                input_signature=[
                    tf.TensorSpec((None, None, None, 3), tf.uint8, name="images")
                ]
            )
            def serve(self, images):
                batch = tf.shape(images)[0]
                return {
                    "detection_boxes": tf.tile([[[0.1, 0.2, 0.8, 0.9]]], [batch, 1, 1]),
                    "detection_scores": tf.fill([batch, 1], 0.9),
                    "detection_classes": tf.ones([batch, 1]),
                    "num_detections": tf.ones([batch]),
                }

        with tempfile.TemporaryDirectory() as directory:
            local = LocalModel()
            tf.saved_model.save(
                local, directory, signatures={"serving_default": local.serve}
            )
            detector = models.load(
                'tensorflow/ssd-mobilenet-v2-320-coco', directory=directory, class_names={1: 'person'}
            )
            managed = detector.predict(
                self.images, batch=2, prompt="person", verbose=False
            )
            self.assertEqual(managed[0].labels, ["person"])
            np.testing.assert_allclose(managed[0].boxes, [[4, 1, 18, 8]], atol=1e-5)
            self.assertIsNone(detector.transform_hook.processor)
            signature = detector.signature
            original = signature(**detector.input_hook(self.images))
            with patch.object(detector, "signature", return_value=original) as call:
                self.assertIs(
                    detector.predict(self.images, native=True, batch=len(self.images), verbose=False), original
                )
                call.assert_called_once()
            self.assertEqual(
                detector.predict(
                    self.images, threshold=0.95, verbose=False
                ).total_objects,
                2,
            )
            native_array = detector.predict(
                np.zeros((10, 20, 3), dtype=np.uint8), native=True, verbose=False
            )
            self.assertEqual(native_array["detection_boxes"].shape, (1, 1, 4))

        with tempfile.TemporaryDirectory() as cache:
            with (
                patch("klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2.files.download"),
                patch("klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2.archive.extract"),
                self.assertRaisesRegex(ValueError, "expected SSD SavedModel"),
            ):
                models.load('tensorflow/ssd-mobilenet-v2-320-coco', cache_dir=cache)

    def test_fixed_shape_tensorflow_signature_uses_real_keras_resize(self):
        if importlib.util.find_spec("tensorflow") is None:
            self.skipTest("TensorFlow is not installed")
        import tensorflow as tf

        class LocalModel(tf.Module):
            @tf.function(input_signature=[
                tf.TensorSpec((None, 8, 12, 3), tf.uint8, name="images"),
            ])
            def serve(self, images):
                batch = tf.shape(images)[0]
                return {
                    "detection_boxes": tf.tile([[[0., 0., 1., 1.]]], [batch, 1, 1]),
                    "detection_scores": tf.reduce_mean(
                        tf.cast(images, tf.float32), axis=[1, 2, 3],
                    )[:, None] / 255,
                    "detection_classes": tf.ones([batch, 1]),
                    "num_detections": tf.ones([batch]),
                    "input_shape": tf.shape(images),
                }

        with tempfile.TemporaryDirectory() as directory:
            native = LocalModel()
            tf.saved_model.save(native, directory, signatures={"serving_default": native.serve})
            detector = models.load(
                'tensorflow/ssd-mobilenet-v2-320-coco', directory=directory, class_names={1: 'person'},
            )
            self.assertIsInstance(detector.transform_hook.processor, tf.keras.Sequential)
            images = [Image.new("RGB", (5, 9), "white"), Image.new("L", (17, 7), 255)]
            raw = detector.predict(images, native=True, batch=len(images), verbose=False)
            np.testing.assert_array_equal(raw["input_shape"].numpy(), [2, 8, 12, 3])
            np.testing.assert_allclose(raw["detection_scores"].numpy(), 1)
            result = detector.predict(images, batch=2, verbose=False)
            np.testing.assert_allclose(result[0].boxes, [[0, 0, 5, 9]])
            np.testing.assert_allclose(result[1].boxes, [[0, 0, 17, 7]])
            with patch.object(detector, "signature", return_value=raw) as signature:
                self.assertIs(detector.predict(images, native=True, batch=len(images), verbose=False), raw)
                signature.assert_called_once()

    def test_keras_presets_build_concrete_classes_and_preserve_raw_outputs(self):
        from contextlib import nullcontext
        from test.models.test_dfine import NativeDFine

        def compose(layers):
            def process(value):
                for layer in layers:
                    value = layer(value)
                return value
            return process

        resizing = Mock(side_effect=lambda height, width, **kwargs: (
            lambda value: np.zeros((len(value), height, width, 3))
        ))
        sequential = Mock(side_effect=compose)

        for registry, library, architecture, count in (
            ("keras-hub/retinanet-resnet50-fpn-coco", "keras_hub", "RetinaNetObjectDetector", 91),
            ("keras-cv/yolo-v8-m-pascalvoc", "keras_cv", "YOLOV8Detector", 20),
        ):
            with self.subTest(registry=registry):
                backend = NativeDFine()
                backend.num_classes = count
                backend.bounding_box_format = "yxyx"
                loader = Mock(return_value=backend)
                keras = SimpleNamespace(
                    Sequential=sequential,
                    layers=SimpleNamespace(Resizing=resizing),
                    backend=SimpleNamespace(backend=lambda: "torch"),
                    device=lambda device: nullcontext(),
                    ops=SimpleNamespace(
                        convert_to_tensor=lambda value, dtype: np.asarray(
                            value, dtype=dtype
                        ),
                    ),
                    utils=SimpleNamespace(
                        unpack_x_y_sample_weight=lambda value: (value, None, None)
                    ),
                )
                facade = SimpleNamespace(
                    models=SimpleNamespace(
                        **{architecture: SimpleNamespace(from_preset=loader)}
                    )
                )
                with patch.dict("sys.modules", {"keras": keras, library: facade}):
                    detector = models.load(registry, device="cpu")
                    managed = detector.predict(self.images, batch=2, verbose=False)
                    self.assertEqual(len(managed), 2)
                    self.assertEqual(managed[0].image_size, (20, 10))
                    if library == "keras_hub":
                        self.assertEqual(detector.names[1], "person")
                        self.assertEqual(detector.names[90], "toothbrush")
                    if library == "keras_cv":
                        resizing.assert_called_once_with(640, 640, data_format="channels_last")
                        sequential.assert_called_once()
                    with patch.object(
                        backend,
                        "decode_predictions",
                        side_effect=AssertionError("decoded native"),
                    ):
                        raw = detector.predict(self.images, native=True, batch=len(self.images), verbose=False)
                    self.assertIs(raw, backend.last_output)
                self.assertEqual(loader.call_args.args[0], detector.model_id)
                self.assertTrue(loader.call_args.kwargs["load_weights"])


if __name__ == "__main__":
    unittest.main()
