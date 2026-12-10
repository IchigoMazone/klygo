"""Run the actual direct training code printed in the guides, without CLI wrappers."""

import ast
import importlib.util
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest

from klygo import datasets, files, models
from examples.training.make_smoke_dataset import make_dataset

ROOT = files.path(__file__).resolve().parents[2]


def code_for(guide, overrides, backend="torch"):
    page = (ROOT / f"docs/training/{guide}.md").read_text(encoding="utf-8")
    section = page.split("## Full runnable source", 1)[1]
    source = re.search(r"```python\n(.*?)\n```", section, re.S).group(1)
    if guide in {"keras", "keras-cv", "keras-hub"}:
        title = "Torch" if backend == "torch" else "TensorFlow"
        section = section.split(f"### Keras with {title}", 1)[1]
        source = re.search(r"```python\n(.*?)\n```", section, re.S).group(1)
    tree = ast.parse(source)
    replaced = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        target = node.targets[0]
        if not isinstance(target, (ast.Name, ast.Tuple, ast.List)):
            continue
        names = (
            [target.id]
            if isinstance(target, ast.Name)
            else [item.id for item in target.elts]
        )
        if any(name in overrides and name not in replaced for name in names):
            value = (
                overrides[names[0]]
                if len(names) == 1
                else tuple(overrides[name] for name in names)
            )
            node.value = ast.parse(repr(value), mode="eval").body
            replaced.update(names)
    if replaced != set(overrides):
        raise AssertionError(f"Unused config overrides: {set(overrides) - replaced}")
    return compile(ast.fix_missing_locations(tree), f"docs/training/{guide}.md", "exec")


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "torchvision", "pycocotools")
    ),
    "Torchvision and pycocotools are optional",
)
class TestDirectTrainingDocs(unittest.TestCase):
    def test_torch_guides_execute_directly_and_resume(self):
        import torch

        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        with tempfile.TemporaryDirectory() as temporary:
            root = files.path(temporary)
            source = make_dataset(root / "yolo")
            coco = root / "coco"
            datasets.convert(
                source, coco, src_format="yolo", dst_format="coco", mode="preserve"
            )
            for guide, model_id in (
                ("torch", "torch/tiny-yolov2-voc"),
                ("torchvision", "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn"),
            ):
                with self.subTest(guide=guide):
                    run = root / guide
                    settings = dict(
                        data=str(coco),
                        output=str(run),
                        epochs=1,
                        batch=2,
                        size=64,
                        device="cpu",
                        amp=False,
                        resume=None,
                    )
                    scope = {"__name__": "__main__"}
                    exec(code_for(guide, settings), scope)
                    self.assertEqual(len(scope["report"]["history"]["epoch"]), 1)
                    del scope
                    settings.update(epochs=2, resume=str(run / "weights/last.pth"))
                    scope = {"__name__": "__main__"}
                    exec(code_for(guide, settings), scope)
                    self.assertEqual(len(scope["report"]["history"]["epoch"]), 2)
                    self.assertTrue(
                        all(
                            math.isfinite(value)
                            for value in scope["report"]["history"]["train/loss"]
                        )
                    )
                    checkpoint = torch.load(
                        run / "weights/last.pth", weights_only=True, map_location="cpu"
                    )
                    self.assertEqual(checkpoint["global_step"], 4)
                    loaded = models.load(model_id, weights=run, device="cpu")
                    self.assertEqual(loaded.names, checkpoint["names"])
                    image = next((coco / "images/train").glob("*.png"))
                    self.assertEqual(len(loaded.predict(str(image), verbose=False)), 1)

    @unittest.skipUnless(
        importlib.util.find_spec("keras") is not None, "Keras is optional"
    )
    def test_keras_guide_native_fit_and_optimizer_resume(self):
        engines = ["torch"]
        if importlib.util.find_spec("tensorflow") is not None:
            engines.append("tensorflow")
        script = r"""
import sys, tempfile
import numpy as np
import torch
from keras import ops
from klygo import files, models
from examples.training.make_smoke_dataset import make_dataset
from test.training.test_native_training_docs import code_for

torch.set_num_threads(2)
engine = sys.argv[1]
with tempfile.TemporaryDirectory() as temporary:
    root = files.path(temporary)
    source = make_dataset(root / "yolo")
    run = root / engine
    settings = dict(source=str(source), output=str(run), epochs=1, batch=2, size=64, seed=42, device="cpu" if engine == "torch" else "/CPU:0", resume=None)
    scope = {"__name__": "__main__"}
    exec(code_for("keras", settings, backend=engine), scope)
    assert int(ops.convert_to_numpy(scope["optimizer"].iterations)) == 2
    assert len(scope["history"].history["loss"]) == 1
    del scope
    settings.update(epochs=2, resume=str(run / "last.keras"))
    scope = {"__name__": "__main__"}
    exec(code_for("keras", settings, backend=engine), scope)
    assert int(ops.convert_to_numpy(scope["optimizer"].iterations)) == 4
    assert len(scope["report"]["history"]["epoch"]) == 2
    assert np.isfinite(scope["history"].history["loss"]).all()
    loaded = models.load("keras/tiny-yolov2-voc", weights=run, device=settings["device"])
    assert loaded.names == {0: "red_object", 1: "green_object"}
    assert len(loaded.predict(str(next((source / "images/train").glob("*.png"))), verbose=False)) == 1
"""
        for engine in engines:
            with self.subTest(engine=engine):
                environment = dict(os.environ, KERAS_BACKEND=engine, CUDA_VISIBLE_DEVICES="")
                result = subprocess.run(
                    [sys.executable, "-c", script, engine],
                    cwd=ROOT,
                    env=environment,
                    text=True,
                    capture_output=True,
                    timeout=180,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(
        importlib.util.find_spec("transformers") is not None, "Transformers is optional"
    )
    def test_hf_native_coco_collator_and_ap_callback(self):
        import copy
        from types import SimpleNamespace
        import torch
        from transformers import DetrImageProcessor
        from torchvision.datasets import CocoDetection

        page = (ROOT / "docs/training/huggingface.md").read_text(encoding="utf-8")
        block = re.search(
            r"```python\n(.*?)\n```", page.split("## Full runnable source", 1)[1], re.S
        ).group(1)
        tree = ast.parse(block)
        definitions = [
            node
            for node in tree.body
            if isinstance(
                node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.FunctionDef)
            )
        ]
        scope = {"__name__": "__main__"}
        exec(
            compile(
                ast.Module(body=definitions, type_ignores=[]),
                "hf-doc-definitions",
                "exec",
            ),
            scope,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = files.path(temporary)
            source = make_dataset(root / "yolo")
            coco = root / "coco"
            datasets.convert(
                source, coco, src_format="yolo", dst_format="coco", mode="preserve"
            )
            train = CocoDetection(
                str(coco / "images"), str(coco / "annotations/instances_train.json")
            )
            val = CocoDetection(
                str(coco / "images"), str(coco / "annotations/instances_val.json")
            )
            processor = DetrImageProcessor(
                size={"shortest_edge": 32, "longest_edge": 64}
            )
            scope.update(
                processor=processor,
                val_dataset=val,
                category_ids=[1, 2],
                category_to_label={1: 0, 2: 1},
            )
            positive = next(train[i] for i in range(len(train)) if train[i][1])
            background = next(train[i] for i in range(len(train)) if not train[i][1])
            original = copy.deepcopy(positive[1])
            batch = scope["collate"]([positive, background])
            self.assertEqual(tuple(batch["pixel_values"].shape), (2, 3, 32, 32))
            self.assertEqual(batch["labels"][0]["class_labels"].tolist(), [0])
            self.assertEqual(tuple(batch["labels"][1]["boxes"].shape), (0, 4))
            self.assertEqual(positive[1], original)

            class Native(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.zeros(1))
                    self.empty = False

                @property
                def device(self):
                    return self.weight.device

                def forward(self, **inputs):
                    logits = (
                        [[[-100.0, -100.0, 100.0]]]
                        if self.empty
                        else [[[10.0, -10.0, -10.0]]]
                    )
                    return SimpleNamespace(
                        logits=torch.tensor(logits),
                        pred_boxes=torch.tensor([[[0.3125, 0.3125, 0.375, 0.375]]]),
                    )

            native = Native()
            callback = scope["ValidationAP"]()
            logged = []
            callback.trainer = SimpleNamespace(log=logged.append)
            for empty in (False, True):
                native.empty = empty
                metrics = {}
                callback.on_evaluate(
                    None, None, SimpleNamespace(), metrics=metrics, model=native
                )
                self.assertTrue(native.training)
                self.assertTrue(0 <= metrics["eval_map"] <= 1)
                self.assertTrue(0 <= metrics["eval_map_50"] <= 1)
            self.assertEqual(len(logged), 2)


if __name__ == "__main__":
    unittest.main()
