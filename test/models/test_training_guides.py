"""Training guide coverage, executable source listings and CLI forwarding."""

import ast
import importlib
import importlib.util
import re
import sys
import subprocess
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
                self.assertIn("reports.load(", text)
                ids = re.findall(r'models\.load\(\s*"([^"]+)"', text)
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

    def test_current_backend_guides_describe_inputs_and_validation_limits(self):
        for guide in GUIDES:
            if guide == "dfine":
                continue
            with self.subTest(guide=guide):
                text = (ROOT / f"docs/training/{guide}.md").read_text(encoding="utf-8")
                for heading in (
                    "Setup and dataset",
                    "Full runnable source",
                    "Weight directory",
                    "Reload and reports",
                    "Validation status",
                ):
                    self.assertIn(f"## {heading}", text)
                if guide in {
                    "torch",
                    "torchvision",
                    "keras",
                    "detectron2",
                    "paddledetection",
                    "rfdetr",
                    "tensorflow",
                }:
                    self.assertIn("metadata", text.lower())
                # Active guides must not invoke the archived training entry.
                self.assertNotIn(
                    "from examples.training.torch_detection import train", text
                )
                self.assertNotIn("python -m examples.training.torch_detection", text)

    def test_guides_call_native_trainers_without_custom_train_wrappers(self):
        native_calls = {
            "torch": "training.torch.train",
            "torchvision": "training.torch.train",
            "huggingface": "trainer.train",
            "ultralytics": "native.train",
            "keras": "view.fit",
            "keras-cv": "model.fit",
            "keras-hub": "model.fit",
            "rfdetr": "model.train",
            "detectron2": "trainer.train",
            "mmdetection": "Runner.from_cfg(cfg).train",
            "super-gradients": "trainer.train",
            "tensorflow": "model_lib_v2.train_loop",
            "dfine": "model.fit",
            "paddledetection": "trainer.train",
        }
        for guide in GUIDES:
            text = (ROOT / f"docs/training/{guide}.md").read_text(encoding="utf-8")
            with self.subTest(guide=guide):
                self.assertNotRegex(
                    text, r"python -m examples\.training\.(?!patch_keras_hub_dfine)"
                )
                blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
                trees = [ast.parse(block) for block in blocks]
                calls = {
                    ast.unparse(node.func)
                    for tree in trees
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Call)
                }
                for tree in trees:
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            self.assertFalse(
                                any(
                                    entry.name.startswith("examples")
                                    for entry in node.names
                                )
                            )
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            self.assertNotEqual(node.name, "train")
                        if isinstance(node, ast.ImportFrom) and (
                            node.module or ""
                        ).startswith("examples.training"):
                            self.fail("Training docs must not import from examples")
                if guide in native_calls:
                    self.assertIn(native_calls[guide], calls)
                if guide not in {"torch", "torchvision"}:
                    self.assertNotIn("training.torch.train", calls)
                if guide in {
                    "torch",
                    "torchvision",
                    "keras",
                    "keras-cv",
                    "keras-hub",
                    "huggingface",
                    "tensorflow",
                    "detectron2",
                    "dfine",
                }:
                    self.assertNotRegex(text, r"(?m)^## .*CLI")

    def test_independent_keras_cells_and_native_coco_loader(self):
        for guide in ("keras", "keras-cv", "keras-hub", "dfine"):
            page = (ROOT / f"docs/training/{guide}.md").read_text(encoding="utf-8")
            for title, engine in (("Torch", "torch"), ("TensorFlow", "tensorflow")):
                with self.subTest(guide=guide, engine=engine):
                    section = page.split(f"### Keras with {title}", 1)[1]
                    block = re.search(r"```python\n(.*?)\n```", section, re.S).group(1)
                    tree = ast.parse(block)
                    self.assertIn(f"KERAS_BACKEND", block)
                    assignments = [
                        node for node in tree.body if isinstance(node, ast.Assign)
                    ]
                    selected = next(
                        node.value.value
                        for node in assignments
                        if isinstance(node.targets[0], ast.Subscript)
                        and "KERAS_BACKEND" in ast.unparse(node.targets[0])
                    )
                    self.assertEqual(selected, engine)
                    calls = {
                        ast.unparse(node.func)
                        for node in ast.walk(tree)
                        if isinstance(node, ast.Call)
                    }
                    self.assertNotIn("keras.backend.backend", calls)
                    if engine == "tensorflow":
                        self.assertIn("keras.device", calls)
                        self.assertNotIn("model.to", calls)
                        self.assertNotIn("native.to", calls)
        hf = (ROOT / "docs/training/huggingface.md").read_text(encoding="utf-8")
        self.assertIn("from torchvision.datasets import CocoDetection", hf)
        self.assertNotIn("class CocoDataset", hf)
        self.assertNotIn("load_split", hf)
        paddle = (ROOT / "docs/training/paddledetection.md").read_text(encoding="utf-8")
        self.assertIn("from ppdet.engine import Trainer", paddle)
        for call in (
            "trainer.train(validate=True)",
            "trainer.resume_weights(resume)",
            "trainer.load_weights(cfg.pretrain_weights)",
        ):
            self.assertIn(call, paddle)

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

    def test_inactive_detection_cli_exits_before_optional_imports(self):
        script = """import sys, runpy
sys.modules['torch'] = None
sys.argv = ['legacy-example']
runpy.run_module('examples.training.torch_detection', run_name='__main__')
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("inactive", result.stdout)

    def test_inactive_detection_function_does_not_invoke_trainer(self):
        if importlib.util.find_spec("torchvision") is None:
            self.skipTest("Torchvision is unavailable")
        from examples.training import torch_detection as recipe

        self.assertFalse(recipe.EXAMPLE_ACTIVE)
        with patch.object(recipe.training.torch, "train") as official_train:
            with self.assertRaisesRegex(RuntimeError, "inactive"):
                recipe.train("missing-dataset", "unused-output", backend="torchvision")
        official_train.assert_not_called()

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
                if module == "torch_detection":
                    self.assertFalse(recipe.EXAMPLE_ACTIVE)
                    with patch.object(recipe, "train") as legacy_train:
                        recipe.main()
                    legacy_train.assert_not_called()
                    continue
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
