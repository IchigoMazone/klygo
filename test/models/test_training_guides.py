"""Training guide coverage, executable source listings and CLI forwarding."""

import ast
import importlib
import importlib.util
import re
import sys
import unittest
from unittest.mock import patch

from klygo import files

ROOT = files.path(__file__).resolve().parents[2]
GUIDES = (
    "torch",
    "torchvision",
    "huggingface",
    "ultralytics",
    "keras",
    "keras-cv",
    "keras-hub",
    "rfdetr",
    "detectron2",
    "mmdetection",
    "super-gradients",
    "tensorflow",
    "paddledetection",
    "dfine",
)


class TestTrainingGuides(unittest.TestCase):
    def test_backend_guides_have_valid_reload_ids_and_compilable_python(self):
        registry = files.load(ROOT / "klygo/models/models.json", verbose=False)
        model_ids = set(registry)
        for entry in registry.values():
            model_ids.update(entry.get("option", {}))
        for guide in GUIDES:
            path = ROOT / f"docs/training/{guide}.md"
            with path.open(encoding="utf-8") as stream:
                text = stream.read()
            with self.subTest(guide=guide):
                self.assertIn("## Weight directory", text)
                self.assertIn("resume", text.lower())
                self.assertIn("CLI", text)
                self.assertIn("reports.load(", text)
                ids = re.findall(r'models\.load\("([^"]+)"', text)
                self.assertTrue(ids)
                for model_id in ids:
                    self.assertIn(model_id, model_ids)
                blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
                self.assertTrue(blocks)
                for number, block in enumerate(blocks):
                    compile(block, f"{path}:{number}", "exec")
                    self.assertFalse(
                        any(
                            isinstance(node, ast.Expr)
                            and isinstance(node.value, ast.Constant)
                            and node.value.value is Ellipsis
                            for node in ast.walk(ast.parse(block))
                        )
                    )

    def test_full_recipe_listings_match_executable_modules(self):
        for guide, module in (
            ("torch", "torch_detection"),
            ("huggingface", "huggingface_detr"),
            ("ultralytics", "ultralytics_detection"),
            ("keras", "keras_detection"),
            ("keras-cv", "keras_family"),
        ):
            with (ROOT / f"examples/training/{module}.py").open(
                encoding="utf-8"
            ) as stream:
                source = (
                    stream.read()
                    .rstrip()
                    .replace(
                        "from ._common import", "from examples.training._common import"
                    )
                    .replace(
                        "from .keras_detection import",
                        "from examples.training.keras_detection import",
                    )
                )
            with (ROOT / f"docs/training/{guide}.md").open(encoding="utf-8") as stream:
                page = stream.read()
            self.assertIn(f"```python\n{source}\n```", page, guide)

    def test_caller_owned_torchvision_example_uses_native_and_managed_hooks(self):
        if importlib.util.find_spec("torchvision") is None:
            self.skipTest("Torchvision is not installed")
        import torch
        from PIL import Image
        from examples.integration.torchvision_coco15 import TorchvisionCOCODetect

        class Native(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, images):
                self.last = [
                    {
                        "boxes": torch.tensor([[1.0, 1.0, 5.0, 5.0]]),
                        "scores": torch.tensor([0.9]),
                        "labels": torch.tensor([1]),
                    }
                    for _ in images
                ]
                return self.last

        native = Native()
        detector = TorchvisionCOCODetect(native, ["background", "red_object"])
        images = [Image.new("RGB", (12, 12))]
        output = detector.predict(images, prompt="red_object", verbose=False)
        self.assertEqual(output[0].labels, ["red_object"])
        for options in ({"raw": True}, {"native": True}):
            payload = detector.predict(images, verbose=False, **options)
            self.assertIs(payload, native.last)

    def test_recipe_cli_forwards_runtime_and_training_controls(self):
        for module in ("torch_detection", "keras_detection", "huggingface_detr"):
            with self.subTest(module=module):
                dependencies = (
                    ["torch"]
                    if module == "torch_detection"
                    else (
                        ["keras"]
                        if module == "keras_detection"
                        else ["transformers", "torch"]
                    )
                )
                if any(importlib.util.find_spec(name) is None for name in dependencies):
                    continue
                recipe = importlib.import_module(f"examples.training.{module}")
                argv = [
                    "recipe",
                    "dataset",
                    "run",
                    "--epochs",
                    "5",
                    "--batch",
                    "3",
                    "--seed",
                    "17",
                    "--device",
                    "cpu",
                    "--skip-test",
                ]
                if module != "huggingface_detr":
                    argv += ["--size", "96"]
                if module == "torch_detection":
                    argv += ["--workers", "2", "--patience", "7"]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(recipe, "train") as train,
                ):
                    recipe.main()
                self.assertEqual(train.call_args.args, ("dataset", "run"))
                options = train.call_args.kwargs
                self.assertEqual(
                    (options["epochs"], options["batch"], options["seed"]), (5, 3, 17)
                )
                self.assertEqual(options["device"], "cpu")
                self.assertFalse(options["evaluate_test"])
                if module != "huggingface_detr":
                    self.assertEqual(options["size"], 96)
                if module == "torch_detection":
                    self.assertEqual((options["workers"], options["patience"]), (2, 7))


if __name__ == "__main__":
    unittest.main()
