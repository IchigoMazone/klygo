"""Public weights-directory routing without optional backend imports."""

import importlib
import tempfile
import unittest
from unittest.mock import patch

from klygo import files, models


class Capture:
    def __init__(self, metadata):
        self.metadata = metadata


class TestCheckpointRuns(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = files.path(self.temporary.name)
        module = importlib.import_module("klygo.models.load")
        self.patch = patch.object(module, "_resolve_class", return_value=Capture)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def touch(self, name):
        path = self.root / name
        files.mkdir(path.parent)
        path.write_bytes(b"fixture")
        return path

    def load(self, model, **kwargs):
        return models.load(model, weights=self.root, **kwargs).metadata["model"]

    def test_best_before_last_and_prefixed_options(self):
        best = self.touch("weights/best.pt")
        self.touch("weights/last.pt")
        loaded = models.load("ultralytics/yolo11n", model_weights=str(self.root))
        self.assertEqual(loaded.metadata["model"]["weights"], str(best.resolve()))

    def test_all_native_file_families(self):
        cases = [
            ("torch/tiny-yolov2-voc", "best.pth"),
            ("torchvision/faster-rcnn-mobilenet-v3-large-320-fpn", "best.pth"),
            ("keras/tiny-yolov2-voc", "best.keras"),
            ("keras-cv/yolo-v8-m-pascalvoc", "best.keras"),
            ("keras-hub/retinanet-resnet50-fpn-coco", "best.keras"),
            ("keras-hub/dfine-nano-coco", "best.keras"),
            ("rfdetr/nano", "checkpoint_best_total.pth"),
            ("super-gradients/yolo-nas-s", "ckpt_best.pth"),
        ]
        for model, filename in cases:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                path = files.path(tmp) / filename
                path.write_bytes(b"fixture")
                options = models.load(model, weights=tmp).metadata["model"]
                self.assertEqual(options["weights"], str(path.resolve()))

    def test_last_pointer_survives_run_relocation(self):
        selected = self.touch("epoch_2.pth")
        self.touch("epoch_1.pth")
        (self.root / "last_checkpoint").write_text(
            "/old/machine/run/epoch_2.pth", encoding="utf-8"
        )
        self.touch("training_config.py")
        options = self.load("mmdet/rtmdet-tiny")
        self.assertEqual(options["weights"], str(selected.resolve()))
        self.assertEqual(
            options["checkpoint_metadata"]["model_config"],
            str((self.root / "training_config.py").resolve()),
        )

    def test_config_and_root_names_with_explicit_override(self):
        self.touch("model_final.pth")
        self.touch("config.yaml")
        files.save(
            self.root / "klygo-checkpoint.json", {"names": ["cat"]}, verbose=False
        )
        options = self.load("detectron2/faster-rcnn-r50-fpn", class_names=["dog"])
        self.assertEqual(options["checkpoint_metadata"]["names"], ["dog"])
        self.assertEqual(options["class_names"], ["dog"])

    def test_paddle_training_yaml_and_recorded_names(self):
        self.touch("model_final.pdparams")
        files.save(
            self.root / "training_config.yaml",
            {"architecture": "PPYOLOE", "names": ["cat"]},
            verbose=False,
        )
        files.save(self.root / "infer_cfg.yml", {"label_list": ["cat"]}, verbose=False)
        options = self.load("paddledetection/ppyoloe-plus-s-coco")
        self.assertEqual(options["checkpoint_metadata"]["names"], ["cat"])
        self.assertTrue(
            options["checkpoint_metadata"]["model_config"].endswith(
                "training_config.yaml"
            )
        )

    def test_missing_and_ambiguous_files_fail_before_import(self):
        with self.assertRaisesRegex(FileNotFoundError, "No supported"):
            self.load("torch/tiny-yolov2-voc")
        self.touch("best_a.pth")
        self.touch("best_b.pth")
        with self.assertRaisesRegex(ValueError, "Ambiguous best"):
            self.load("torch/tiny-yolov2-voc")

    def test_missing_or_ambiguous_training_config(self):
        self.touch("best.pth")
        with self.assertRaisesRegex(FileNotFoundError, "No training config"):
            self.load("mmdet/rtmdet-tiny")
        self.touch("a.py")
        self.touch("b.py")
        with self.assertRaisesRegex(ValueError, "Ambiguous training config"):
            self.load("mmdet/rtmdet-tiny")
        options = self.load("mmdet/rtmdet-tiny", model_config="explicit.py")
        self.assertEqual(options["model_config"], "explicit.py")

    def test_file_sidecar_relative_config_and_precedence(self):
        chosen = self.touch("weights/best.pth")
        self.touch("weights/model.py")
        files.save(
            self.root / "klygo-checkpoint.json", {"names": ["root"]}, verbose=False
        )
        files.save(
            str(chosen) + ".json",
            {"names": ["file"], "model_config": "model.py"},
            verbose=False,
        )
        options = self.load("mmdet/rtmdet-tiny")
        self.assertEqual(options["checkpoint_metadata"]["names"], ["file"])
        self.assertEqual(
            options["checkpoint_metadata"]["model_config"],
            str(chosen.parent / "model.py"),
        )

    def test_hf_export_and_latest_trainer_best_pointer(self):
        for step in (1, 2):
            self.touch(f"checkpoint-{step}/model.safetensors")
            files.save(self.root / f"checkpoint-{step}/config.json", {}, verbose=False)
            files.save(
                self.root / f"checkpoint-{step}/trainer_state.json",
                {"best_model_checkpoint": f"checkpoint-{step}"},
                verbose=False,
            )
        options = self.load("huggingface/detr-resnet-50")
        self.assertEqual(
            options["weights"], str((self.root / "checkpoint-2").resolve())
        )
        self.touch("export/model.safetensors")
        files.save(self.root / "export/config.json", {}, verbose=False)
        self.assertEqual(
            self.load("huggingface/detr-resnet-50")["weights"],
            str((self.root / "export").resolve()),
        )

    def test_hf_without_best_uses_recorded_step_order(self):
        for step in (2, 10):
            self.touch(f"checkpoint-{step}/pytorch_model.bin")
            files.save(self.root / f"checkpoint-{step}/config.json", {}, verbose=False)
        self.assertTrue(
            self.load("huggingface/detr-resnet-50")["weights"].endswith("checkpoint-10")
        )

    def test_ultralytics_does_not_forward_metadata_to_predict(self):
        self.touch("weights/best.pt")
        files.save(
            self.root / "klygo-checkpoint.json", {"names": ["cat"]}, verbose=False
        )
        self.assertNotIn("checkpoint_metadata", self.load("ultralytics/yolo11n"))

    def test_native_hf_directory_unchanged(self):
        files.save(self.root / "config.json", {}, verbose=False)
        options = self.load("huggingface/detr-resnet-50")
        self.assertEqual(options["weights"], self.root)
        self.assertNotIn("checkpoint_metadata", options)

    def test_savedmodel_export_and_names(self):
        self.touch("exported/saved_model/saved_model.pb")
        files.save(
            self.root / "klygo-checkpoint.json", {"names": {1: "cat"}}, verbose=False
        )
        options = self.load("tensorflow/ssd-mobilenet-v2-320-coco")
        self.assertTrue(options["weights"].endswith("saved_model"))
        self.assertEqual(options["checkpoint_metadata"]["names"], {"1": "cat"})

    def test_plain_files_and_unknown_custom_directories_unchanged(self):
        path = self.touch("native.pth")
        result = models.load("torch/tiny-yolov2-voc", weights=path)
        self.assertEqual(result.metadata["model"]["weights"], path)


class TestNativeRunLoad(unittest.TestCase):
    def test_torch_run_weights_names_and_inference(self):
        import torch
        from PIL import Image
        from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2

        native = TinyYOLOV2([[1.0, 1.0]] * 5, num_classes=2).eval()
        with tempfile.TemporaryDirectory() as directory:
            root = files.path(directory)
            files.mkdir(root / "weights")
            torch.save(
                {
                    "state_dict": native.state_dict(),
                    "names": ["cat", "dog"],
                    "preprocessing": {"image_size": 32},
                },
                root / "weights/best.pth",
            )
            detector = models.load("torch/tiny-yolov2-voc", weights=root, device="cpu")
            self.assertEqual(detector.names, {0: "cat", 1: "dog"})
            torch.testing.assert_close(
                detector.model.model[-1].weight, native.model[-1].weight
            )
            result = detector.predict(Image.new("RGB", (40, 32)), verbose=False)
            self.assertEqual(len(result), 1)
            self.assertEqual(result.names, {0: "cat", 1: "dog"})


if __name__ == "__main__":
    unittest.main()
