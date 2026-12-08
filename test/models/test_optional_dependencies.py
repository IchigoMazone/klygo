"""Packaging and lazy-import contracts for optional model frameworks."""

import subprocess
import sys
import tomlkit
import unittest
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[2]


class TestOptionalModelDependencies(unittest.TestCase):
    def test_model_frameworks_are_not_core_dependencies(self):
        with open(REPOSITORY / "pyproject.toml", "r", encoding="utf-8") as project_file:
            project = tomlkit.load(project_file).unwrap()["project"]

        dependencies = {item.split("<", 1)[0].split(">", 1)[0] for item in project["dependencies"]}
        self.assertNotIn("torch", dependencies)
        self.assertNotIn("transformers", dependencies)
        self.assertNotIn("ultralytics", dependencies)
        self.assertNotIn("torchvision", dependencies)
        self.assertNotIn("keras-hub", dependencies)
        self.assertNotIn("super-gradients", dependencies)
        self.assertNotIn("rfdetr", dependencies)

    def test_each_model_stack_has_an_install_extra(self):
        with open(REPOSITORY / "pyproject.toml", "r", encoding="utf-8") as project_file:
            optional = tomlkit.load(project_file).unwrap()["project"]["optional-dependencies"]

        self.assertEqual(optional["torch"], ["torch>=2.7,<3.0", "torchvision>=0.22,<1.0"])
        self.assertEqual(
            optional["transformers"],
            ["torch>=2.7,<3.0", "transformers>=4.50,<6.0", "timm>=1.0.11"],
        )
        self.assertEqual(optional["ultralytics"], ["ultralytics"])
        self.assertNotIn("super-gradients", optional)  # Upstream NumPy pin conflicts with core.
        self.assertEqual(optional["rfdetr"], ["rfdetr>=1.13,<1.14"])
        self.assertEqual(optional["torchvision"], ["torch>=2.7,<3.0", "torchvision>=0.22,<1.0"])
        self.assertEqual(optional["keras-hub"], ["torch>=2.7,<3.0", "keras-hub"])
        self.assertEqual(
            set(optional["models"]),
            {"torch>=2.7,<3.0", "transformers>=4.50,<6.0", "timm>=1.0.11", "ultralytics", "torchvision>=0.22,<1.0", "keras-hub"},
        )

    def test_core_and_models_import_without_optional_frameworks(self):
        script = r'''
import builtins
import sys

blocked_roots = {
    "jax", "keras", "keras_hub", "tensorflow", "torch", "torchvision", "transformers", "ultralytics",
    "detectron2", "mmcv", "mmengine", "mmdet", "paddle", "ppdet", "deploy", "keras_cv", "super_gradients", "rfdetr", "supervision"
}
real_import = builtins.__import__

def block_optional(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".", 1)[0] in blocked_roots:
        raise ImportError(f"blocked optional dependency: {name}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = block_optional
import klygo
import klygo.models

assert not blocked_roots.intersection(sys.modules)
'''
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_importing_models_does_not_eagerly_load_installed_frameworks(self):
        script = r'''
import sys
import klygo.models

frameworks = {"jax", "keras", "tensorflow", "torch", "torchvision", "transformers", "ultralytics",
              "detectron2", "mmcv", "mmengine", "mmdet", "paddle", "ppdet", "deploy", "keras_cv", "super_gradients", "rfdetr", "supervision"}
assert not frameworks.intersection(sys.modules), frameworks.intersection(sys.modules)
'''
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_missing_model_extras_raise_actionable_errors(self):
        script = r'''
import builtins
import importlib

blocked_roots = {"keras", "keras_hub", "tensorflow", "torch", "torchvision", "transformers", "ultralytics",
                 "detectron2", "mmcv", "mmengine", "mmdet", "paddle", "ppdet", "deploy", "keras_cv", "super_gradients", "rfdetr", "supervision"}
real_import = builtins.__import__

def block_optional(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".", 1)[0] in blocked_roots:
        raise ImportError(f"blocked optional dependency: {name}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = block_optional
for module_name, extra in (
    ("klygo.models.detection.detectors.torch_tiny_yolov2", "klygo[torch]"),
    ("klygo.models.detection.detectors.keras_tiny_yolov2", "klygo[keras]"),
    ("klygo.models.detection.detectors.huggingface_florence2", "klygo[florence2]"),
    ("klygo.models.detection.detectors.huggingface_grounding_dino", "klygo[transformers]"),
    ("klygo.models.detection.detectors.torchvision_faster_rcnn", "klygo[torchvision]"),
    ("klygo.models.detection.detectors.ultralytics_yolo", "klygo[ultralytics]"),
    ("klygo.models.detection.detectors.huggingface_locate_anything", "klygo[locate-anything]"),
    ("klygo.models.detection.detectors.detectron2_faster_rcnn", "Detectron2"),
    ("klygo.models.detection.detectors.mmdet_rtmdet", "MMDetection"),
    ("klygo.models.detection.detectors.tensorflow_ssd_mobilenet_v2", "tensorflow"),
    ("klygo.models.detection.detectors.paddle_ppyoloe", "PaddleDetection"),
    ("klygo.models.detection.detectors.keras_hub_retinanet", "keras-hub"),
    ("klygo.models.detection.detectors.keras_cv_yolov8", "keras-cv"),
    ("klygo.models.detection.detectors.super_gradients_yolo_nas", "SuperGradients"),
    ("klygo.models.detection.detectors.roboflow_rf_detr", "klygo[rfdetr]"),
):
    try:
        importlib.import_module(module_name)
    except ImportError as exc:
        assert extra in str(exc), (module_name, str(exc))
    else:
        raise AssertionError(f"{module_name} did not report its missing extra")
'''
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_readme_documents_pip_and_uv_for_model_extras(self):
        readme = (REPOSITORY / "README.md").read_text(encoding="utf-8")
        for extra in ("transformers", "ultralytics", "torchvision", "keras-hub", "models", "rfdetr"):
            with self.subTest(extra=extra):
                self.assertIn(f'pip install "klygo[{extra}]"', readme)
                self.assertIn(f'uv add "klygo[{extra}]"', readme)
                self.assertIn(f'uv pip install "klygo[{extra}]"', readme)


if __name__ == "__main__":
    unittest.main()
