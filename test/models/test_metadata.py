"""Behavioral tests for flat model metadata and parameter resolution."""

import importlib
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import PIL.Image

from klygo import Config, config, files, models
from klygo.models import utils
from klygo.models.detection.base import Detector
from klygo.models.load import _resolve


class RecordingDetector(Detector):
    def forward(self, images, prompt=None, **kwargs):
        self.runtime_metadata = self.metadata
        return [{"boxes": [], "scores": [], "labels": []} for _ in images]


class TestModelMetadata(unittest.TestCase):
    def setUp(self):
        self.flags = models.flags("model", "processor", "post")
        self.priority = models.priority(
            self.flags,
            model=("device",),
            processor=("size",),
            post=("threshold",),
        )
        self.details = models.details(
            name="Example detector",
            task="Object-Detection",
            backend="Custom",
            library="custom",
        )
        self.definition = models.metadata(
            details=self.details,
            flags=self.flags,
            priority=self.priority,
        )

    def test_metadata_declares_flags_without_initializing_parameters(self):
        self.assertNotIn("config", self.definition)
        self.assertIsNone(self.definition["class"])
        self.assertEqual(tuple(self.definition.flags), tuple(self.flags))
        self.assertNotIn("model", self.definition)
        self.assertNotIn("processor", self.definition)
        self.assertNotIn("post", self.definition)

    def test_metadata_rejects_loader_implementations(self):
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'implementation'"):
            models.metadata(
                details=self.details,
                flags=self.flags,
                implementation=RecordingDetector,
            )

    def test_details_requires_core_fields_and_keeps_extra_information(self):
        details = models.details(
            name="  Example detector  ",
            task="Object-Detection",
            backend="Custom",
            library="custom",
            version="v2",
            num_params=None,
        )

        self.assertEqual(details.name, "Example detector")
        self.assertEqual(details.version, "v2")
        self.assertNotIn("num_params", details)

        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            models.details(
                name=" ",
                task="Object-Detection",
                backend="Custom",
                library="custom",
            )

    def test_configure_resolves_priority_names_without_prefixes(self):
        result = models.configure(
            "weights.pt",
            metadata=self.definition,
            device="cuda",
            size=800,
            threshold=0.4,
        )

        self.assertEqual(result["model"]["device"], "cuda")
        self.assertEqual(result["processor"]["size"], 800)
        self.assertEqual(result["post"]["threshold"], 0.4)
        self.assertEqual(result.model.device, "cuda")
        self.assertEqual(result.processor.size, 800)

    def test_metadata_keeps_one_shape_with_one_two_or_three_components(self):
        only_flags = models.metadata(self.flags)
        with_priority = models.metadata(self.flags, self.priority)
        complete = models.metadata(self.flags, self.priority, self.details)

        for result in (only_flags, with_priority, complete):
            self.assertEqual(
                set(result),
                {"flags", "priority", "details", "class"},
            )
            self.assertIsNone(result["class"])

        self.assertIsNone(only_flags.priority)
        self.assertIsNone(only_flags.details)
        self.assertEqual(tuple(with_priority.priority.post), ("threshold",))
        self.assertIsNone(with_priority.details)
        self.assertEqual(complete.details.name, "Example detector")

    def test_configure_attaches_a_serializable_implementation(self):
        result = models.configure(
            "weights.pt",
            metadata=self.definition,
            implementation=RecordingDetector,
        )

        self.assertEqual(
            result["class"],
            f"{RecordingDetector.__module__}.RecordingDetector",
        )
        self.assertIsInstance(models.load(result), RecordingDetector)

    def test_configure_builds_metadata_components_directly(self):
        result = models.configure(
            "weights.pt",
            flags=("encoder", "decode"),
            priority={
                "encoder": ("device",),
                "decode": ("threshold",),
            },
            details={
                "name": "Direct detector",
                "task": "Object-Detection",
                "backend": "Custom",
                "library": "custom",
            },
            implementation=RecordingDetector,
            device="cuda",
            threshold=0.4,
            encoder_compile=True,
        )

        self.assertEqual(tuple(result.flags), ("encoder", "decode"))
        self.assertEqual(result.details.name, "Direct detector")
        self.assertEqual(result.encoder.device, "cuda")
        self.assertTrue(result.encoder.compile)
        self.assertEqual(result.decode.threshold, 0.4)
        self.assertEqual(
            result["class"],
            f"{RecordingDetector.__module__}.RecordingDetector",
        )

    def test_configure_uses_declared_flags(self):
        result = models.configure(
            "weights.pt",
            metadata=self.definition,
        )

        self.assertEqual(
            tuple(result.flags),
            ("model", "processor", "post"),
        )

        custom = models.configure(
            "weights.pt",
            flags=("model", "post"),
            model_device="cuda",
            post_threshold=0.5,
        )
        self.assertEqual(tuple(custom.flags), ("model", "post"))
        self.assertNotIn("processor", custom)

    def test_configure_replaces_init_in_the_public_api(self):
        self.assertTrue(callable(models.configure))
        self.assertFalse(hasattr(models, "conf"))
        self.assertTrue(callable(models.details))
        self.assertTrue(callable(models.flags))
        self.assertFalse(hasattr(models, "init"))
        self.assertFalse(hasattr(models, "profile"))

    def test_boolean_flags_control_predict_overrides_only(self):
        flags = models.flags(model=False, processor=True, post=True)
        definition = models.metadata(
            flags,
            models.priority(flags, model=("device",), post=("threshold",)),
            self.details,
        )
        configured = models.configure(
            "recording",
            metadata=definition,
            implementation=RecordingDetector,
            device="cuda",
            threshold=0.4,
        )

        self.assertIs(configured.flags.model, False)
        self.assertIs(configured.flags.processor, True)
        detector = RecordingDetector(configured)
        detector.predict(
            PIL.Image.new("RGB", (8, 8)),
            threshold=0.8,
            verbose=False,
        )
        self.assertEqual(detector.runtime_metadata.post.threshold, 0.8)

        with self.assertRaisesRegex(ValueError, "locked at predict time"):
            detector.predict(
                PIL.Image.new("RGB", (8, 8)),
                device="cpu",
                verbose=False,
            )

    def test_config_round_trips_metadata_and_conf_in_all_structured_formats(self):
        flags = models.flags(model=False, processor=True, post=True)
        definition = models.metadata(
            flags,
            models.priority(flags, post=("threshold",)),
            self.details,
        )
        configured = models.configure(
            "recording",
            metadata=definition,
            implementation=RecordingDetector,
            threshold=0.6,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for suffix in ("json", "yaml", "toml"):
                with self.subTest(suffix=suffix):
                    definition_path = root / f"metadata.{suffix}"
                    definition_manager = Config.create_default(
                        definition_path,
                        metadata=definition,
                        verbose=False,
                    )
                    self.assertIsNone(definition_manager.to_dict()["class"])
                    self.assertIs(
                        definition_manager.to_dict()["flags"]["model"],
                        False,
                    )

                    configured_path = root / f"configured.{suffix}"
                    configured_manager = Config.create_default(
                        configured_path,
                        metadata=configured,
                        verbose=False,
                    )
                    loaded = models.load(configured_manager)
                    self.assertIsInstance(loaded, RecordingDetector)
                    self.assertIs(loaded.metadata.flags.model, False)
                    self.assertEqual(loaded.metadata.post.threshold, 0.6)

    def test_non_priority_names_require_a_group_prefix(self):
        result = models.configure(
            "weights.pt",
            metadata=self.definition,
            processor_do_resize=False,
        )
        self.assertIs(result["processor"]["do_resize"], False)

        with self.assertRaisesRegex(ValueError, "neither a priority parameter"):
            models.configure(
                "weights.pt",
                metadata=self.definition,
                do_resize=False,
            )

    def test_flags_reject_parameters_from_undeclared_groups_everywhere(self):
        definition = models.metadata(
            models.flags("processor"),
            {"processor": ("size",)},
        )
        configured = models.configure(
            "processor-only",
            metadata=definition,
            size=640,
        )
        self.assertEqual(configured.processor.size, 640)
        self.assertNotIn("model", configured)

        with self.assertRaisesRegex(ValueError, "Available groups: \\('processor',\\)"):
            models.configure(
                "processor-only",
                metadata=definition,
                model_device="cuda",
            )

        with self.assertRaisesRegex(ValueError, "Available groups: \\('processor',\\)"):
            models.configure(
                "processor-only",
                metadata=definition,
                model={"device": "cuda"},
            )

        detector = RecordingDetector(configured)
        with self.assertRaisesRegex(ValueError, "Available groups: \\('processor',\\)"):
            detector.predict(
                PIL.Image.new("RGB", (8, 8)),
                model_device="cuda",
                verbose=False,
            )

    def test_duplicate_parameter_destinations_raise(self):
        with self.assertRaisesRegex(ValueError, "provided more than once"):
            models.configure(
                "weights.pt",
                metadata=self.definition,
                threshold=0.4,
                post_threshold=0.5,
            )

    def test_priority_rejects_unknown_and_duplicate_groups(self):
        with self.assertRaisesRegex(ValueError, "not present in metadata"):
            models.priority(self.flags, tracker=("max_age",))

        with self.assertRaisesRegex(ValueError, "multiple groups"):
            models.priority(
                self.flags,
                model=("size",),
                processor=("size",),
            )

    def test_priority_rejects_execution_control_names(self):
        for control in ("stream", "native", "raw", "batch", "workers", "prefetch", "vid_stride", "max_frames", "packed", "verbose"):
            with self.subTest(control=control):
                with self.assertRaisesRegex(ValueError, "cannot be declared as a priority parameter"):
                    models.priority(self.flags, model=(control,))

    def test_legacy_config_wrapper_is_flattened(self):
        legacy = {
            "config": {
                "model": {"device": "cpu"},
                "post": {"threshold": 0.25},
            },
            "priority": {"post": ("threshold",)},
        }

        result = models.configure(
            "weights.pt",
            metadata=legacy,
            threshold=0.5,
        )

        self.assertNotIn("config", result)
        self.assertEqual(result["post"]["threshold"], 0.5)

    def test_resolving_runtime_metadata_does_not_mutate_defaults(self):
        resolved = utils.resolve_metadata(self.definition, {"threshold": 0.9})

        self.assertEqual(resolved["post"]["threshold"], 0.9)
        self.assertNotIn("post", self.definition)

    def test_namespaced_registry_load_and_export_preserve_all_native_ids(self):
        expected = {'ultralytics/yolov8s-world': 'yolov8s-world.pt',
         'ultralytics/yolov8s-worldv2': 'yolov8s-worldv2.pt',
         'ultralytics/yolov8m-world': 'yolov8m-world.pt',
         'ultralytics/yolov8m-worldv2': 'yolov8m-worldv2.pt',
         'ultralytics/yolov8l-world': 'yolov8l-world.pt',
         'ultralytics/yolov8l-worldv2': 'yolov8l-worldv2.pt',
         'ultralytics/yolov8x-world': 'yolov8x-world.pt',
         'ultralytics/yolov8x-worldv2': 'yolov8x-worldv2.pt',
         'ultralytics/yolov8n': 'yolov8n.pt',
         'ultralytics/yolov8s': 'yolov8s.pt',
         'ultralytics/yolov8m': 'yolov8m.pt',
         'ultralytics/yolov8l': 'yolov8l.pt',
         'ultralytics/yolov8x': 'yolov8x.pt',
         'ultralytics/yolo11n': 'yolo11n.pt',
         'ultralytics/yolo11s': 'yolo11s.pt',
         'ultralytics/yolo11m': 'yolo11m.pt',
         'ultralytics/yolo11l': 'yolo11l.pt',
         'ultralytics/yolo11x': 'yolo11x.pt',
         'ultralytics/yolo26n': 'yolo26n.pt',
         'ultralytics/yolo26s': 'yolo26s.pt',
         'ultralytics/yolo26m': 'yolo26m.pt',
         'ultralytics/yolo26l': 'yolo26l.pt',
         'ultralytics/yolo26x': 'yolo26x.pt',
         'huggingface/locate-anything-3b': 'nvidia/LocateAnything-3B',
         'torchvision/faster-rcnn-mobilenet-v3-large-fpn': 'fasterrcnn_mobilenet_v3_large_fpn',
         'huggingface/grounding-dino-base': 'IDEA-Research/grounding-dino-base',
         'huggingface/grounding-dino-tiny': 'IDEA-Research/grounding-dino-tiny',
         'keras-hub/dfine-nano-coco': 'dfine_nano_coco',
         'detectron2/faster-rcnn-r50-fpn': 'COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml',
         'mmdet/rtmdet-tiny': 'rtmdet_tiny_8xb32-300e_coco',
         'tensorflow/ssd-mobilenet-v2-320-coco': 'ssd_mobilenet_v2_320x320_coco17_tpu-8',
         'paddledetection/ppyoloe-plus-s-coco': 'ppyoloe/ppyoloe_plus_crn_s_80e_coco',
         'keras-hub/retinanet-resnet50-fpn-coco': 'retinanet_resnet50_fpn_coco',
         'keras-cv/yolo-v8-m-pascalvoc': 'yolo_v8_m_pascalvoc',
         'torch/tiny-yolov2-voc': 'torch-tiny-yolov2-voc',
         'keras/tiny-yolov2-voc': 'keras-tiny-yolov2-voc',
         'huggingface/florence-2-base': 'florence-community/Florence-2-base',
         'super-gradients/yolo-nas-s': 'yolo_nas_s',
         'super-gradients/yolo-nas-m': 'yolo_nas_m',
         'super-gradients/yolo-nas-l': 'yolo_nas_l',
         'rfdetr/nano': 'RFDETRNano',
         'rfdetr/small': 'RFDETRSmall',
         'rfdetr/medium': 'RFDETRMedium',
         'rfdetr/large': 'RFDETRLarge',
         'rfdetr/base': 'RFDETRBase',
         'ultralytics/rtdetr-l': 'rtdetr-l.pt',
         'ultralytics/rtdetr-x': 'rtdetr-x.pt',
         'keras-hub/dfine-small-coco': 'dfine_small_coco',
         'keras-hub/dfine-medium-coco': 'dfine_medium_coco',
         'keras-hub/dfine-large-coco': 'dfine_large_coco',
         'keras-hub/dfine-xlarge-coco': 'dfine_xlarge_coco',
         'huggingface/florence-2-large': 'florence-community/Florence-2-large',
         'tensorflow/ssd-mobilenet-v2-fpnlite-320-coco': 'ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8',
         'tensorflow/ssd-mobilenet-v2-fpnlite-640-coco': 'ssd_mobilenet_v2_fpnlite_640x640_coco17_tpu-8',
         'tensorflow/ssd-mobilenet-v1-fpn-640-coco': 'ssd_mobilenet_v1_fpn_640x640_coco17_tpu-8',
         'torchvision/faster-rcnn-mobilenet-v3-large-320-fpn': 'fasterrcnn_mobilenet_v3_large_320_fpn',
         'torchvision/faster-rcnn-resnet50-fpn-v2': 'fasterrcnn_resnet50_fpn_v2',
         'detectron2/faster-rcnn-r101-fpn': 'COCO-Detection/faster_rcnn_R_101_FPN_3x.yaml',
         'detectron2/faster-rcnn-x101-fpn': 'COCO-Detection/faster_rcnn_X_101_32x8d_FPN_3x.yaml',
         'mmdet/rtmdet-s': 'rtmdet_s_8xb32-300e_coco',
         'mmdet/rtmdet-m': 'rtmdet_m_8xb32-300e_coco',
         'mmdet/rtmdet-l': 'rtmdet_l_8xb32-300e_coco',
         'mmdet/rtmdet-x': 'rtmdet_x_8xb32-300e_coco',
         'paddledetection/ppyoloe-plus-m-coco': 'ppyoloe/ppyoloe_plus_crn_m_80e_coco',
         'paddledetection/ppyoloe-plus-l-coco': 'ppyoloe/ppyoloe_plus_crn_l_80e_coco',
         'paddledetection/ppyoloe-plus-x-coco': 'ppyoloe/ppyoloe_plus_crn_x_80e_coco',
         'keras-hub/retinanet-resnet50-fpn-v2-coco': 'retinanet_resnet50_fpn_v2_coco'}
        expected.update({
            f"huggingface/detr-{variant}": f"facebook/detr-{variant}"
            for variant in ("resnet-50", "resnet-101", "resnet-50-dc5", "resnet-101-dc5")
        })
        self.assertEqual(len(expected), 71)
        load_module = importlib.import_module("klygo.models.load")
        registry_names = {
            variant
            for name, entry in load_module._get_registry().items()
            for variant in entry.get("option", {name: entry})
        }
        self.assertEqual(registry_names, set(expected))
        with TemporaryDirectory() as directory, patch.object(
            load_module, "_resolve_class", return_value=RecordingDetector
        ):
            for index, (name, native_id) in enumerate(expected.items()):
                with self.subTest(name=name):
                    self.assertRegex(name, r"^[a-z0-9-]+/[a-z0-9-]+$")
                    detector = models.load(name)
                    self.assertEqual(detector.model_id, native_id)
                    destination = files.join(directory, f"model-{index}.json")
                    models.export(name, destination)
                    restored = models.load(destination)
                    self.assertEqual(restored.model_id, native_id)
                    self.assertEqual(restored.metadata, detector.metadata)
        for invalid in (
            "grounding-dino-base", "locate-anything", "dfine_nano_coco",
            "rfdetr/not-a-variant", "ultralytics/yolo11z",
            "huggingface/grounding-dino-tiny-extra", "other/yolo11n",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "does not exist in registry"):
                    models.load(invalid)

    def test_registry_uses_flat_metadata_and_model_specific_groups(self):
        grounding_dino = _resolve('huggingface/grounding-dino-base')
        locate_anything = _resolve('huggingface/locate-anything-3b')
        yolo = _resolve('ultralytics/yolo11n')
        yolo_world = _resolve('ultralytics/yolov8m-worldv2')

        self.assertNotIn("config", grounding_dino)
        self.assertIn("processor", grounding_dino)
        self.assertNotIn("config", yolo)
        self.assertNotIn("processor", yolo)
        self.assertIn("threshold", yolo["priority"]["post"])
        self.assertIsNone(yolo["model"]["weights"])
        self.assertIsNone(grounding_dino["model"]["weights"])
        self.assertIn("device_map", locate_anything["priority"]["model"])
        priority_device_map = models.configure(
            locate_anything["model_id"],
            metadata=locate_anything,
            device_map="auto",
        )
        prefixed_device_map = models.configure(
            locate_anything["model_id"],
            metadata=locate_anything,
            model_device_map="balanced",
        )
        self.assertEqual(priority_device_map.model.device_map, "auto")
        self.assertEqual(prefixed_device_map.model.device_map, "balanced")
        self.assertEqual(grounding_dino["details"]["num_params"], "232M")
        self.assertEqual(
            tuple(grounding_dino["flags"]),
            ("model", "processor", "post"),
        )
        self.assertEqual(tuple(yolo["flags"]), ("model", "post"))
        self.assertEqual(yolo_world["model_id"], "yolov8m-worldv2.pt")

    def test_yolo_world_registry_lists_every_official_checkpoint(self):
        checkpoints = (
            "yolov8s-world.pt",
            "yolov8s-worldv2.pt",
            "yolov8m-world.pt",
            "yolov8m-worldv2.pt",
            "yolov8l-world.pt",
            "yolov8l-worldv2.pt",
            "yolov8x-world.pt",
            "yolov8x-worldv2.pt",
        )

        for checkpoint in checkpoints:
            with self.subTest(checkpoint=checkpoint):
                self.assertEqual(_resolve("ultralytics/" + checkpoint.removesuffix(".pt"))["model_id"], checkpoint)

    def test_yolo_registry_lists_current_detection_checkpoints(self):
        expected = {
            "yolo11n.pt": "2.6M",
            "yolo11s.pt": "9.4M",
            "yolo11m.pt": "20.1M",
            "yolo11l.pt": "25.3M",
            "yolo11x.pt": "56.9M",
            "yolo26n.pt": "2.4M",
            "yolo26s.pt": "9.5M",
            "yolo26m.pt": "20.4M",
            "yolo26l.pt": "24.8M",
            "yolo26x.pt": "55.7M",
        }

        for checkpoint, num_params in expected.items():
            with self.subTest(checkpoint=checkpoint):
                entry = _resolve("ultralytics/" + checkpoint.removesuffix(".pt"))
                self.assertEqual(entry["model_id"], checkpoint)
                self.assertEqual(entry["details"]["num_params"], num_params)

        self.assertIsNone(_resolve("yolo11n-seg.pt"))
        self.assertIsNone(_resolve("yolo26n-cls.pt"))

    def test_registry_equivalent_names_resolve_to_backend_model_ids(self):
        equivalent_names = [
            ("ultralytics/yolo11n", "yolo11n.pt"),
            (files.path("ultralytics/yolo11n"), "yolo11n.pt"),
            ("  ultralytics/yolo11n  ", "yolo11n.pt"),
            ("huggingface/grounding-dino-base", "IDEA-Research/grounding-dino-base"),
            (files.path("huggingface/grounding-dino-base"), "IDEA-Research/grounding-dino-base"),
            ("huggingface/locate-anything-3b", "nvidia/LocateAnything-3B"),
            (files.path("huggingface/locate-anything-3b"), "nvidia/LocateAnything-3B"),
            ("ultralytics/yolov8n", "yolov8n.pt"),
        ]
        for name, expected_id in equivalent_names:
            with self.subTest(name=str(name)):
                entry = _resolve(name)
                self.assertIsNotNone(entry, f"Could not resolve {name}")
                self.assertEqual(entry["model_id"], expected_id)

        invalid_names = (
            "yolo11n",
            "idea-research/grounding-dino-base",
            "idea-reseach/grounding-dino-base",
            "locateanything",
            "nvidia/locate-anything-3b",
            "nvidia/locateanything-3b",
            "yolov8n",
        )
        for name in invalid_names:
            with self.subTest(name=name):
                self.assertIsNone(_resolve(name))
                with self.assertRaisesRegex(ValueError, "does not exist in registry"):
                    models.load(name)

    def test_load_configures_registry_entries_through_the_canonical_pipeline(self):
        load_module = importlib.import_module("klygo.models.load")
        with patch.object(
            load_module,
            "_resolve_class",
            return_value=RecordingDetector,
        ):
            detector = models.load(
                "ultralytics/yolo11n",
                device="cpu",
                threshold=0.4,
            )

        self.assertEqual(detector.model_id, "yolo11n.pt")
        self.assertEqual(detector.flags, ("model", "post"))
        self.assertEqual(detector.metadata.model.device, "cpu")
        self.assertEqual(detector.metadata.post.threshold, 0.4)
        self.assertEqual(detector.details.library, "ultralytics")

    def test_load_rejects_non_detection_yolo_weights(self):
        with TemporaryDirectory() as directory:
            weight_path = files.join(directory, "yolo11n-seg.pt")
            files.copy(__file__, weight_path)
            with self.assertRaisesRegex(ValueError, "does not exist in registry"):
                models.load(weight_path)

    def test_detector_resolves_metadata_once_before_forward(self):
        detector = RecordingDetector(
            models.configure("recording", metadata=self.definition)
        )

        detector.predict(
            PIL.Image.new("RGB", (8, 8)),
            threshold=0.75,
            verbose=False,
        )

        self.assertEqual(detector.runtime_metadata["post"]["threshold"], 0.75)
        self.assertEqual(detector.metadata.post, {})
        self.assertTrue(detector.has_flag("processor"))
        self.assertFalse(detector.has_flag("tracker"))
        self.assertFalse(hasattr(detector, "parse_config"))
        self.assertFalse(hasattr(detector, "split_kwargs"))
        self.assertEqual(detector.flags, ("model", "processor", "post"))

    def test_detector_call_is_an_exact_predict_alias(self):
        detector = RecordingDetector(
            models.configure("recording", metadata=self.definition)
        )
        image = PIL.Image.new("RGB", (8, 8))

        result = detector(image, threshold=0.72, verbose=False)

        self.assertEqual(result.count, 1)
        self.assertEqual(detector.runtime_metadata.post.threshold, 0.72)

        with self.assertRaisesRegex(ValueError, "neither a priority parameter"):
            detector(image, unknown=1, verbose=False)

    def test_create_default_preserves_the_same_metadata(self):
        initialized = models.configure(
            "recording",
            metadata=self.definition,
            implementation=RecordingDetector,
            device="cuda",
            threshold=0.6,
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.yaml"
            manager = Config.create_default(
                path,
                metadata=initialized,
                verbose=False,
            )

            self.assertNotIn("default", manager.to_dict())
            self.assertEqual(manager.to_dict()["post"]["threshold"], 0.6)

            loaded = Config(path).load(verbose=False)
            self.assertEqual(loaded.model.device, "cuda")
            self.assertEqual(loaded.post.threshold, 0.6)

            from_manager = models.load(manager)
            self.assertIsInstance(from_manager, RecordingDetector)
            self.assertEqual(from_manager.metadata.model.device, "cuda")
            with self.assertRaisesRegex(TypeError, "config.load"):
                models.load(path)

    def test_load_rejects_directory_paths(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "does not accept directory"):
                models.load(directory)

    def test_export_writes_reloadable_config_json(self):
        load_module = importlib.import_module("klygo.models.load")

        with patch.object(load_module, "_resolve_class", return_value=RecordingDetector):
            detector = models.load(
                'ultralytics/yolo11n',
                device="cpu",
                threshold=0.55,
            )

            with TemporaryDirectory() as directory:
                output_path = files.join(directory, "detector.json")
                self.assertIsNone(detector.export(output_path))
                exported = files.load(output_path, verbose=False)

                self.assertEqual(exported["model_id"], "yolo11n.pt")
                self.assertEqual(
                    exported["class"],
                    "klygo.models.detection.YOLODetect",
                )
                self.assertEqual(exported["details"]["library"], "ultralytics")
                self.assertEqual(exported["model"]["device"], "cpu")
                self.assertEqual(exported["post"]["threshold"], 0.55)
                restored = models.load(output_path)
                self.assertIsInstance(restored, RecordingDetector)
                self.assertEqual(restored.model_id, "yolo11n.pt")
                self.assertEqual(restored.metadata.post.threshold, 0.55)
                with self.assertRaises(FileExistsError):
                    detector.export(output_path)
                self.assertIsNone(detector.export(output_path, overwrite=True))

                with self.assertRaisesRegex(ValueError, "requires a .json file"):
                    detector.export(files.join(directory, "detector.yaml"))

    def test_export_resolves_registry_names_without_loading_weights(self):
        load_module = importlib.import_module("klygo.models.load")
        with TemporaryDirectory() as directory:
            output_path = files.join(directory, "yolo.json")
            result = models.export(
                "ultralytics/yolo11n",
                output_path,
                device="cpu",
                threshold=0.6,
            )
            self.assertIsNone(result)
            exported = files.load(output_path, verbose=False)

            self.assertEqual(exported["model_id"], "yolo11n.pt")
            self.assertEqual(exported["class"], "klygo.models.detection.YOLODetect")
            self.assertEqual(exported["model"]["device"], "cpu")
            self.assertIsNone(exported["model"]["weights"])
            self.assertEqual(exported["post"]["threshold"], 0.6)
            with patch.object(
                load_module,
                "_resolve_class",
                return_value=RecordingDetector,
            ):
                restored = models.load(output_path)
            self.assertIsInstance(restored, RecordingDetector)
            self.assertEqual(restored.model_id, "yolo11n.pt")

            with self.assertRaisesRegex(ValueError, "does not exist in registry"):
                models.export("missing-model", files.join(directory, "missing.json"))

    def test_load_rejects_json_not_created_by_model_export(self):
        with TemporaryDirectory() as directory:
            path = files.join(directory, "other.json")
            files.save(path, {"model_id": "incomplete"}, verbose=False)
            with self.assertRaisesRegex(ValueError, "only accepts JSON files created"):
                models.load(path)

    def test_loaded_yolo_export_can_point_to_trained_pt_weights(self):
        load_module = importlib.import_module("klygo.models.load")
        with TemporaryDirectory() as directory:
            export_path = files.join(directory, "yolo.json")
            weight_path = files.join(directory, "trained.pt")
            models.export('ultralytics/yolo11n', export_path)
            files.copy(__file__, weight_path)
            edited = config.set(
                config.load(export_path, verbose=False),
                "model.weights",
                str(weight_path),
            )

            with patch.object(
                load_module,
                "_resolve_class",
                return_value=RecordingDetector,
            ):
                restored = models.load(edited)

            self.assertEqual(restored.model_id, "yolo11n.pt")
            self.assertEqual(restored.metadata.model.weights, str(weight_path))

    def test_load_accepts_weight_priority_and_prefixed_overrides(self):
        flags = models.flags(model=False, post=True)
        definition = models.metadata(
            flags=flags,
            priority=models.priority(
                flags,
                model=("weights",),
                post=("threshold",),
            ),
            details=models.details(
                name="Recording detector",
                task="Object-Detection",
                backend="Test",
                library="unittest",
            ),
        )
        configured = models.configure(
            "recording",
            metadata=definition,
            implementation=RecordingDetector,
            model={"weights": None},
            post={"threshold": 0.25},
        )

        loaded_weights = models.load(configured, weights="trained_weights.pt")
        self.assertEqual(loaded_weights.metadata.model.weights, "trained_weights.pt")

        loaded_prefixed = models.load(configured, model_weights="trained_prefixed.pt")
        self.assertEqual(loaded_prefixed.metadata.model.weights, "trained_prefixed.pt")

        with self.assertRaisesRegex(
            ValueError,
            "neither a priority parameter nor prefixed",
        ):
            models.load(configured, weight="trained_weight.pt")

        with self.assertRaisesRegex(
            ValueError,
            "was provided more than once",
        ):
            models.load(configured, weights="a.pt", model_weights="b.pt")

    def test_hugging_face_exports_preserve_weight_sources_in_config(self):
        load_module = importlib.import_module("klygo.models.load")
        cases = (
            "huggingface/grounding-dino-base",
            "huggingface/locate-anything-3b",
        )
        with TemporaryDirectory() as directory:
            local_path = files.join(directory, "local-model.bin")
            files.copy(__file__, local_path)
            for index, model_name in enumerate(cases):
                with self.subTest(model_name=model_name):
                    export_path = files.join(directory, f"model-{index}.json")
                    models.export(model_name, export_path)
                    edited = config.set(
                        config.load(export_path, verbose=False),
                        "model.weights",
                        str(local_path),
                    )
                    with patch.object(
                        load_module,
                        "_resolve_class",
                        return_value=RecordingDetector,
                    ):
                        restored = models.load(edited)
                    self.assertEqual(restored.metadata.model.weights, str(local_path))

    def test_create_default_rejects_mixed_default_and_metadata_modes(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                Config.create_default(
                    Path(directory) / "invalid.yaml",
                    default_data={"default": {"root": "."}},
                    metadata=self.definition,
                    verbose=False,
                )


if __name__ == "__main__":
    unittest.main()
