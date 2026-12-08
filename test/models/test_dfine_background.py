"""Native D-FINE empty-target gradients and reviewed dependency-patch safety."""

import importlib.util
from importlib import metadata
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from klygo import files
from examples.training.patch_keras_hub_dfine import digest, patch_sources, read_source


@unittest.skipUnless(
    importlib.util.find_spec("keras_hub"), "Requires optional KerasHub"
)
class TestDFineBackground(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("KERAS_BACKEND", "torch")
        import keras

        if keras.backend.backend() != "torch":
            raise unittest.SkipTest(
                "Torch gradient checks; TensorFlow is checked separately"
            )
        import torch

        cls.torch = torch
        cls.keras = keras
        cls.distribution = metadata.distribution("keras-hub")
        cls.patch_spec = files.load(
            Path(__file__).parents[2]
            / "examples/training/patches/keras_hub_dfine.json",
            verbose=False,
        )
        if cls.distribution.version not in cls.patch_spec["versions"]:
            raise unittest.SkipTest("Requires a reviewed KerasHub source revision")
        cls.native_root = Path(
            cls.distribution.locate_file("keras_hub/src/models/d_fine")
        )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "source"
        self.root.mkdir()
        for name in ("d_fine_loss.py", "d_fine_object_detector.py"):
            text = read_source(self.native_root / name)
            expected = self.patch_spec["versions"][self.distribution.version][name]
            if digest(text) == expected["after"]:
                for change in reversed(self.patch_spec["files"][name]["replacements"]):
                    text = text.replace(change["after"], change["before"])
            self.assertEqual(digest(text), expected["before"])
            (self.root / name).write_text(text, encoding="utf-8")
        self.backup = Path(self.temp.name) / "backup"

    def loss_module(self):
        patch_sources(self.root, self.distribution.version, self.backup)
        spec = importlib.util.spec_from_file_location(
            "dfine_patched_loss_test", self.root / "d_fine_loss.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_empty_targets_produce_negative_class_gradients_and_zero_box_loss(self):
        torch = self.torch
        loss = self.loss_module()
        logits = torch.zeros((2, 3, 2), requires_grad=True)
        boxes = torch.full((2, 3, 4), 0.25, requires_grad=True)
        output = {"logits": logits, "pred_boxes": boxes}
        target = [
            {"labels": torch.empty(0, dtype=torch.int32), "boxes": torch.empty((0, 4))}
        ]
        indices = loss.hungarian_matcher(
            output,
            target,
            torch.tensor([0, 0]),
            True,
            0.25,
            2.0,
            5.0,
            2.0,
            2.0,
            SimpleNamespace(num_queries=3),
        )
        self.assertEqual(int(indices[2].sum()), 0)
        classification = loss.compute_vfl_loss(
            output, target, indices, 1.0, 2, 0.25, 2.0
        )["loss_vfl"]
        regression = loss.compute_box_losses(output, target, indices, 1.0)
        self.assertTrue(torch.isfinite(classification))
        self.assertGreater(float(classification.detach()), 0)
        self.assertEqual(float(regression["loss_bbox"].detach()), 0)
        self.assertEqual(float(regression["loss_ciou"].detach()), 0)
        (classification + sum(regression.values())).backward()
        self.assertTrue(torch.all(logits.grad > 0))
        self.assertTrue(torch.all(boxes.grad == 0))

    def test_batch_target_offsets_and_padded_assignments_preserve_positive_query_zero(
        self,
    ):
        torch = self.torch
        loss = self.loss_module()
        boxes = torch.tensor(
            [
                [[0.2, 0.2, 0.1, 0.1]] * 3,
                [[0.5, 0.5, 0.1, 0.1]] * 3,
                [[0.8, 0.8, 0.1, 0.1]] * 3,
            ]
        )
        logits = torch.zeros((3, 3, 2), requires_grad=True)
        targets = [
            {
                "labels": torch.tensor([0, 1]),
                "boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]),
            }
        ]
        output = {"logits": logits, "pred_boxes": boxes}
        indices = loss.hungarian_matcher(
            output,
            targets,
            torch.tensor([1, 0, 1]),
            True,
            0.25,
            2.0,
            5.0,
            2.0,
            2.0,
            SimpleNamespace(num_queries=3),
        )
        self.assertEqual(indices[2].sum(dim=1).tolist(), [1, 0, 1])
        self.assertEqual(indices[1][2][indices[2][2]].tolist(), [1])
        loss.compute_vfl_loss(output, targets, indices, 2.0, 2, 0.25, 2.0)[
            "loss_vfl"
        ].backward()
        for batch, cid in [(0, 0), (2, 1)]:
            query = int(indices[0][batch][indices[2][batch]][0])
            self.assertLess(float(logits.grad[batch, query, cid]), 0)
        self.assertTrue(torch.all(logits.grad[1] > 0))

    def test_patch_is_idempotent_and_rejects_modified_sources(self):
        originals = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.assertTrue(
            patch_sources(self.root, self.distribution.version, self.backup)
        )
        self.assertFalse(
            patch_sources(self.root, self.distribution.version, self.backup)
        )
        for name, data in originals.items():
            self.assertEqual((self.backup / name).read_bytes(), data)
        with (self.root / "d_fine_loss.py").open("a", encoding="utf-8") as stream:
            stream.write("# custom edit")
        with self.assertRaisesRegex(RuntimeError, "Unrecognized"):
            patch_sources(self.root, self.distribution.version, self.backup)

    def test_failed_second_publish_restores_both_sources(self):
        from klygo import files

        original = {p.name: p.read_bytes() for p in self.root.iterdir()}
        move = files.move
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated publish failure")
            return move(*args, **kwargs)

        with patch.object(files, "move", side_effect=fail_second):
            with self.assertRaises(OSError):
                patch_sources(self.root, self.distribution.version, self.backup)
        for name, data in original.items():
            self.assertEqual((self.root / name).read_bytes(), data)


if __name__ == "__main__":
    unittest.main()
