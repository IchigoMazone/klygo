"""Task-independent training, monitor/report parity, resume and checkpoint safety."""

from collections import namedtuple, OrderedDict
import importlib.util
import builtins
import math
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from klygo import files, training, reports, graphics

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Torch is optional")
class TestTorchTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = files.path(self.temporary.name)
        self.writer_module = None
        original_import = builtins.__import__

        def optional_import(name, *args, **kwargs):
            if name == "torch.utils.tensorboard":
                if self.writer_module is None:
                    raise ImportError(
                        "TensorBoard intentionally unavailable in this test"
                    )
                return self.writer_module
            return original_import(name, *args, **kwargs)

        self.import_patch = patch("builtins.__import__", side_effect=optional_import)
        self.import_patch.start()
        self.addCleanup(self.import_patch.stop)

    def fixture(self, shuffled=False, dropout=False):
        torch.manual_seed(8)
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 5),
            torch.nn.Dropout(0.2) if dropout else torch.nn.Identity(),
            torch.nn.Linear(5, 1),
        )
        data = TensorDataset(
            torch.arange(21, dtype=torch.float32).reshape(7, 3) / 20,
            torch.arange(7, dtype=torch.float32)[:, None] / 7,
        )
        loader = DataLoader(
            data,
            batch_size=3,
            shuffle=shuffled,
            generator=torch.Generator().manual_seed(31),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        return model, loader, optimizer

    def run_training(self, *, output=None, **options):
        model, loader, optimizer = self.fixture()
        report = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            epochs=options.pop("epochs", 2),
            output=output or self.root / "run",
            verbose=False,
            **options,
        )
        return model, loader, optimizer, report

    def test_default_regression_report_and_metadata_absent(self):
        model, loader, optimizer, report = self.run_training()
        self.assertEqual(
            set(report),
            {
                "source",
                "config",
                "best_epoch",
                "total_time_s",
                "best_metrics",
                "history",
            },
        )
        self.assertEqual(report["history"]["epoch"], [1, 2])
        self.assertEqual(report["config"]["selection_metric"], "train/loss")
        self.assertGreater(report["total_time_s"], 0)
        self.assertTrue(model.training)
        checkpoint = torch.load(self.root / "run/weights/last.pth", weights_only=True)
        self.assertEqual(checkpoint["global_step"], 6)
        self.assertEqual(checkpoint["format_version"], 1)
        self.assertEqual(checkpoint["backend"], "torch")
        self.assertFalse(files.exists(self.root / "run/tensorboard"))

    def test_classification_and_segmentation_with_default_steps(self):
        for task in ("classification", "segmentation"):
            with self.subTest(task=task):
                torch.manual_seed(9)
                if task == "classification":
                    model = torch.nn.Linear(3, 2)
                    inputs, targets = torch.randn(6, 3), torch.tensor(
                        [0, 1, 0, 1, 0, 1]
                    )
                else:
                    model = torch.nn.Conv2d(3, 2, 1)
                    inputs, targets = torch.randn(6, 3, 4, 4), torch.randint(
                        0, 2, (6, 4, 4)
                    )
                loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                report = training.torch.train(
                    model,
                    loader,
                    optimizer,
                    val_loader=loader,
                    criterion=torch.nn.CrossEntropyLoss(),
                    epochs=2,
                    output=self.root / task,
                    verbose=False,
                )
                self.assertEqual(report["config"]["selection_metric"], "val/loss")
                self.assertTrue(
                    all(
                        math.isfinite(value)
                        for value in report["history"]["train/loss"]
                    )
                )

    def test_unequal_batch_loss_is_sample_weighted(self):
        model = torch.nn.Linear(1, 1, bias=False)
        model.weight.data.zero_()
        loader = DataLoader(
            TensorDataset(torch.ones(3, 1), torch.tensor([[1.0], [1.0], [3.0]])),
            batch_size=2,
        )
        report = training.torch.train(
            model,
            loader,
            torch.optim.SGD(model.parameters(), lr=0),
            val_loader=loader,
            criterion=torch.nn.MSELoss(),
            epochs=1,
            output=self.root / "weighted",
            verbose=False,
        )
        self.assertAlmostEqual(report["history"]["train/loss"][0], 11 / 3)
        self.assertAlmostEqual(report["history"]["val/loss"][0], 11 / 3)

    def test_custom_nested_batches_and_loss_components(self):
        Batch = namedtuple("Batch", "inputs targets marker")
        marker = object()
        model = torch.nn.Linear(3, 1)
        loader = [Batch(OrderedDict(x=torch.ones(2, 3)), torch.zeros(2, 1), marker)]
        seen = []

        def step(model, batch, *, criterion, device):
            self.assertIsInstance(batch, Batch)
            self.assertIsInstance(batch.inputs, OrderedDict)
            self.assertIs(batch.marker, marker)
            seen.append(device.type)
            loss = model(batch.inputs["x"]).square().mean()
            return {"loss": loss, "components/box": loss, "num_samples": 2}

        report = training.torch.train(
            model,
            loader,
            torch.optim.SGD(model.parameters(), lr=0.1),
            train_step=step,
            epochs=2,
            device="cpu",
            output=self.root / "nested",
            verbose=False,
        )
        self.assertEqual(seen, ["cpu", "cpu"])
        self.assertIn("train/components/box", report["history"])

    def test_full_validation_callback_monitor_and_early_stopping(self):
        model, loader, optimizer = self.fixture()
        seen = []

        def validation(model, whole_loader, *, criterion, device):
            self.assertIs(whole_loader, loader)
            self.assertFalse(model.training)
            self.assertFalse(torch.is_grad_enabled())
            seen.append(device.type)
            return {"accuracy": 1 - len(seen) / 10, "custom_score": 4.0}

        report = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            val_loader=loader,
            validation_step=validation,
            epochs=5,
            patience=1,
            monitor="accuracy",
            device="cpu",
            output=self.root / "metrics",
            verbose=False,
        )
        self.assertEqual(seen, ["cpu", "cpu"])
        self.assertEqual(report["history"]["epoch"], [1, 2])
        self.assertEqual(report["best_epoch"], 1)
        loaded = reports.load(self.root / "metrics", format="torch")
        self.assertEqual(loaded["best_epoch"], 1)
        self.assertEqual(loaded["config"]["selection_metric"], "accuracy")
        self.assertIn("custom_score", loaded["history"])
        self.assertEqual(
            torch.load(self.root / "metrics/weights/last.pth", weights_only=True)[
                "early_stopping"
            ],
            1,
        )
        grouped = reports.aggregate_runs(
            {"classification": [report]}, metric_names=("accuracy", "custom_score")
        )
        graphics.curves(
            grouped,
            metric="loss",
            split="train",
            show=False,
            save_path=self.root / "curve.png",
        )
        self.assertTrue(files.is_file(self.root / "curve.png"))

    def test_scheduler_variants_and_clipping(self):
        for kind in ("step", "plateau"):
            with self.subTest(kind=kind):
                model, loader, optimizer = self.fixture()
                if kind == "step":
                    scheduler = torch.optim.lr_scheduler.StepLR(
                        optimizer, step_size=1, gamma=0.5
                    )
                else:
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, patience=0, factor=0.5
                    )
                validation = lambda *args, **kwargs: {"loss": 1.0}
                with patch(
                    "torch.nn.utils.clip_grad_norm_",
                    wraps=torch.nn.utils.clip_grad_norm_,
                ) as clip:
                    report = training.torch.train(
                        model,
                        loader,
                        optimizer,
                        criterion=torch.nn.MSELoss(),
                        val_loader=loader,
                        validation_step=validation,
                        scheduler=scheduler,
                        clip_grad=1.0,
                        epochs=3,
                        output=self.root / kind,
                        verbose=False,
                    )
                self.assertEqual(clip.call_count, 9)
                self.assertAlmostEqual(
                    optimizer.param_groups[0]["lr"], 0.0125 if kind == "step" else 0.025
                )

    def test_cpu_amp_and_invalid_precision_device(self):
        _, _, _, report = self.run_training(amp=True, epochs=1)
        self.assertTrue(report["config"]["amp"])
        model, loader, optimizer = self.fixture()
        with self.assertRaisesRegex(ValueError, "AMP"):
            training.torch.train(
                model,
                loader,
                optimizer,
                criterion=torch.nn.MSELoss(),
                device="meta",
                amp=True,
                output=self.root / "invalid",
            )

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available(), "CUDA is unavailable"
    )
    def test_cuda_amp_on_and_off(self):
        for amp in (False, True):
            with self.subTest(amp=amp):
                _, _, _, report = self.run_training(
                    output=self.root / str(amp), device="cuda:0", amp=amp, epochs=1
                )
                self.assertEqual(report["config"]["device"], "cuda:0")

    def test_fresh_resume_matches_continuous_weights_optimizer_and_rng(self):
        model, loader, optimizer = self.fixture(shuffled=True, dropout=True)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.8)
        full = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            scheduler=scheduler,
            epochs=3,
            output=self.root / "full",
            verbose=False,
        )
        model, loader, optimizer = self.fixture(shuffled=True, dropout=True)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.8)
        training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            scheduler=scheduler,
            epochs=1,
            output=self.root / "split",
            verbose=False,
        )
        model, loader, optimizer = self.fixture(shuffled=True, dropout=True)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.8)
        resumed = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            scheduler=scheduler,
            epochs=3,
            resume=self.root / "split/weights/last.pth",
            output=self.root / "split",
            verbose=False,
        )
        a = torch.load(self.root / "full/weights/last.pth", weights_only=True)
        b = torch.load(self.root / "split/weights/last.pth", weights_only=True)
        for key, value in a["state_dict"].items():
            torch.testing.assert_close(value, b["state_dict"][key], rtol=0, atol=0)
        for key, value in a["optimizer"]["state"].items():
            torch.testing.assert_close(
                value["momentum_buffer"],
                b["optimizer"]["state"][key]["momentum_buffer"],
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            a["rng_state"]["torch"], b["rng_state"]["torch"], rtol=0, atol=0
        )
        self.assertEqual(a["global_step"], b["global_step"])
        self.assertEqual(resumed["history"]["epoch"], [1, 2, 3])
        self.assertEqual(full["best_epoch"], resumed["best_epoch"])
        self.assertEqual(a["scheduler"], b["scheduler"])

    def test_validation_loader_generator_is_restored(self):
        def setup():
            model, loader, optimizer = self.fixture()
            validation = DataLoader(
                loader.dataset,
                batch_size=2,
                shuffle=True,
                generator=torch.Generator().manual_seed(91),
            )
            return model, loader, optimizer, validation

        model, loader, optimizer, validation = setup()
        training.torch.train(
            model,
            loader,
            optimizer,
            val_loader=validation,
            criterion=torch.nn.MSELoss(),
            epochs=3,
            output=self.root / "val-full",
            verbose=False,
        )
        expected = validation.generator.get_state().clone()
        model, loader, optimizer, validation = setup()
        training.torch.train(
            model,
            loader,
            optimizer,
            val_loader=validation,
            criterion=torch.nn.MSELoss(),
            epochs=1,
            output=self.root / "val-split",
            verbose=False,
        )
        model, loader, optimizer, validation = setup()
        training.torch.train(
            model,
            loader,
            optimizer,
            val_loader=validation,
            criterion=torch.nn.MSELoss(),
            epochs=3,
            output=self.root / "val-split",
            resume=self.root / "val-split/weights/last.pth",
            verbose=False,
        )
        torch.testing.assert_close(
            validation.generator.get_state(), expected, rtol=0, atol=0
        )

    def test_normalized_metric_collisions_are_rejected(self):
        model, loader, optimizer = self.fixture()

        def step(model, batch, *, criterion, device):
            loss = model(batch[0]).square().mean()
            return {"loss": loss, "accuracy": 1.0, "train/accuracy": 2.0}

        with self.assertRaisesRegex(ValueError, "collide"):
            training.torch.train(
                model,
                loader,
                optimizer,
                train_step=step,
                epochs=1,
                output=self.root / "collision",
                verbose=False,
            )
        model, loader, optimizer = self.fixture()
        with self.assertRaisesRegex(ValueError, "collide"):
            training.torch.train(
                model,
                loader,
                optimizer,
                val_loader=loader,
                criterion=torch.nn.MSELoss(),
                validation_step=lambda *a, **k: {"loss": 1.0, "val/loss": 2.0},
                epochs=1,
                output=self.root / "val-collision",
                verbose=False,
            )

    def test_resume_from_best_rolls_back_last_and_history_before_failure(self):
        model, loader, optimizer = self.fixture()
        scores = iter([0.9, 0.8, 0.7])
        training.torch.train(
            model,
            loader,
            optimizer,
            val_loader=loader,
            criterion=torch.nn.MSELoss(),
            validation_step=lambda *a, **k: {"accuracy": next(scores)},
            monitor="accuracy",
            epochs=3,
            patience=None,
            output=self.root / "rollback",
            verbose=False,
        )
        model, loader, optimizer = self.fixture()

        def fail(*args, **kwargs):
            raise RuntimeError("interrupted after rollback")

        with self.assertRaisesRegex(RuntimeError, "rollback"):
            training.torch.train(
                model,
                loader,
                optimizer,
                val_loader=loader,
                criterion=torch.nn.MSELoss(),
                train_step=fail,
                validation_step=lambda *a, **k: {"accuracy": 0.8},
                epochs=3,
                resume=self.root / "rollback/weights/best.pth",
                output=self.root / "rollback",
                verbose=False,
            )
        checkpoint = torch.load(
            self.root / "rollback/weights/last.pth", weights_only=True
        )
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertEqual(
            [
                int(row["epoch"])
                for row in files.load(self.root / "rollback/results.csv", verbose=False)
            ],
            [1],
        )

    def test_resume_rejects_mismatched_best_checkpoint(self):
        model, loader, optimizer = self.fixture()
        scores = iter([0.9, 0.8])
        training.torch.train(
            model,
            loader,
            optimizer,
            val_loader=loader,
            criterion=torch.nn.MSELoss(),
            validation_step=lambda *a, **k: {"accuracy": next(scores)},
            monitor="accuracy",
            epochs=2,
            output=self.root / "best-match",
            verbose=False,
        )
        files.copy(
            self.root / "best-match/weights/last.pth",
            self.root / "best-match/weights/best.pth",
            overwrite=True,
        )
        model, loader, optimizer = self.fixture()
        with self.assertRaisesRegex(ValueError, "best checkpoint matching"):
            training.torch.train(
                model,
                loader,
                optimizer,
                val_loader=loader,
                criterion=torch.nn.MSELoss(),
                validation_step=lambda *a, **k: {"accuracy": 0.7},
                epochs=3,
                resume=self.root / "best-match/weights/last.pth",
                output=self.root / "best-match",
                verbose=False,
            )

    def test_publication_failure_keeps_checkpoint_and_cleans_pending_files(self):
        original = torch.save

        def save(state, path):
            if state.get("epoch") == 2:
                raise OSError("injected save failure")
            return original(state, path)

        with (
            patch("torch.save", side_effect=save),
            self.assertRaisesRegex(OSError, "injected"),
        ):
            self.run_training(epochs=3)
        checkpoint = torch.load(self.root / "run/weights/last.pth", weights_only=True)
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertFalse(files.find(self.root / "run/weights", "*.pending"))
        model, loader, optimizer = self.fixture()
        report = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            epochs=2,
            resume=self.root / "run/weights/last.pth",
            output=self.root / "run",
            verbose=False,
        )
        self.assertEqual(report["history"]["epoch"], [1, 2])

    def test_resume_recovers_csv_after_completed_checkpoint(self):
        original = files.save

        def fail(path, *args, **kwargs):
            if files.path(path).name == "results.csv":
                raise OSError("csv publication failure")
            return original(path, *args, **kwargs)

        with (
            patch("klygo.training.torch.files.save", side_effect=fail),
            self.assertRaises(OSError),
        ):
            self.run_training(epochs=1)
        self.assertTrue(files.exists(self.root / "run/weights/last.pth"))
        model, loader, optimizer = self.fixture()
        report = training.torch.train(
            model,
            loader,
            optimizer,
            criterion=torch.nn.MSELoss(),
            epochs=2,
            resume=self.root / "run/weights/last.pth",
            output=self.root / "run",
            verbose=False,
        )
        self.assertEqual(report["history"]["epoch"], [1, 2])

    def test_invalid_callbacks_metrics_and_monitor(self):
        bad_steps = [
            lambda *a, **k: {"loss": 1.0},
            lambda *a, **k: {"loss": torch.ones(2, requires_grad=True)},
            lambda *a, **k: {"loss": torch.tensor(float("nan"), requires_grad=True)},
        ]
        for index, step in enumerate(bad_steps):
            with (
                self.subTest(step=index),
                self.assertRaises((ValueError, FloatingPointError)),
            ):
                self.run_training(output=self.root / f"bad{index}", train_step=step)
        for index, options in enumerate(
            (
                {"monitor": "missing"},
                {"monitor": "train/loss", "mode": "sideways"},
                {
                    "monitor": "unknown_direction",
                    "val_loader": [0],
                    "validation_step": lambda *a, **k: {"unknown_direction": 1.0},
                },
                {
                    "monitor": "accuracy",
                    "val_loader": [0],
                    "validation_step": lambda *a, **k: {"accuracy": float("nan")},
                },
            )
        ):
            with self.subTest(options=index), self.assertRaises(ValueError):
                self.run_training(output=self.root / f"metric{index}", **options)

    def test_callback_failure_closes_writer_and_restores_model_mode(self):
        model, loader, optimizer = self.fixture()
        model.eval()
        writer = Mock()
        module = SimpleNamespace(SummaryWriter=Mock(return_value=writer))

        def fail(*args, **kwargs):
            raise RuntimeError("callback failure")

        self.writer_module = module
        with self.assertRaisesRegex(RuntimeError, "callback failure"):
            training.torch.train(
                model, loader, optimizer, train_step=fail, output=self.root / "failure"
            )
        writer.close.assert_called_once()
        self.assertFalse(model.training)

    def test_metadata_serialization_collisions_and_wrong_optimizer(self):
        for index, metadata in enumerate(
            (
                {"optimizer": {}},
                {"names": {"x": object()}},
                {"model_config": {"bad": float("nan")}},
                {"preprocessing": {"stream": True}},
            )
        ):
            with (
                self.subTest(metadata=index),
                self.assertRaises((ValueError, TypeError)),
            ):
                self.run_training(output=self.root / f"meta{index}", metadata=metadata)
        model, loader, _ = self.fixture()
        wrong = torch.optim.SGD(torch.nn.Linear(3, 1).parameters(), lr=0.1)
        with self.assertRaisesRegex(ValueError, "Optimizer"):
            training.torch.train(
                model,
                loader,
                wrong,
                criterion=torch.nn.MSELoss(),
                output=self.root / "wrong",
            )

    def test_argument_and_scheduler_validation_before_outputs(self):
        for key, value in (
            ("epochs", True),
            ("patience", 0),
            ("clip_grad", float("nan")),
            ("seed", 2**32),
            ("amp", "yes"),
        ):
            with self.subTest(key=key), self.assertRaises((ValueError, TypeError)):
                self.run_training(output=self.root / key, **{key: value})
            self.assertFalse(files.exists(self.root / key))
        model, loader, optimizer = self.fixture()
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=0.1, total_steps=20
        )
        with self.assertRaisesRegex(ValueError, "Per-update"):
            training.torch.train(
                model,
                loader,
                optimizer,
                criterion=torch.nn.MSELoss(),
                scheduler=scheduler,
                output=self.root / "onecycle",
            )
        with self.assertRaisesRegex(TypeError, "one-shot"):
            training.torch.train(
                model,
                iter(loader),
                optimizer,
                criterion=torch.nn.MSELoss(),
                output=self.root / "iterator",
            )
        with self.assertRaisesRegex(ValueError, "empty"):
            training.torch.train(
                model,
                [],
                optimizer,
                criterion=torch.nn.MSELoss(),
                output=self.root / "empty",
            )

    def test_resume_rejects_unrelated_runs_optimizer_architecture_and_metadata(self):
        _, _, _, _ = self.run_training(metadata={"names": {0: "a"}})
        model, loader, optimizer = self.fixture()
        with self.assertRaisesRegex(ValueError, "metadata"):
            training.torch.train(
                model,
                loader,
                optimizer,
                criterion=torch.nn.MSELoss(),
                metadata={"names": {0: "b"}},
                resume=self.root / "run/weights/last.pth",
                output=self.root / "run",
                epochs=3,
                verbose=False,
            )
        with self.assertRaisesRegex(FileExistsError, "empty"):
            training.torch.train(
                model,
                loader,
                optimizer,
                criterion=torch.nn.MSELoss(),
                output=self.root / "run",
            )
        with self.assertRaisesRegex(ValueError, "optimizer"):
            training.torch.train(
                model,
                loader,
                torch.optim.Adam(model.parameters()),
                criterion=torch.nn.MSELoss(),
                resume=self.root / "run/weights/last.pth",
                output=self.root / "run",
                epochs=3,
                verbose=False,
            )
        files.mkdir(self.root / "unrelated")
        files.save(
            self.root / "unrelated/args.yaml", {"run_id": "other"}, verbose=False
        )
        with self.assertRaisesRegex(ValueError, "another output"):
            training.torch.train(
                model,
                loader,
                optimizer,
                criterion=torch.nn.MSELoss(),
                resume=self.root / "run/weights/last.pth",
                output=self.root / "unrelated",
                epochs=3,
                verbose=False,
            )

    def test_registered_tiny_checkpoint_roundtrip_and_explicit_load_overrides(self):
        if importlib.util.find_spec("torchvision") is None:
            self.skipTest("Torchvision transforms are unavailable")
        from PIL import Image
        from klygo import models

        detector = models.load(
            "torch/tiny-yolov2-voc",
            class_names={0: "red", 1: "blue"},
            image_size=32,
            device="cpu",
        )
        model = detector.model
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        def step(model, batch, *, criterion, device):
            return {"loss": model(batch).square().mean(), "num_samples": batch.shape[0]}

        metadata = {
            "model_id": "torch/tiny-yolov2-voc",
            "names": {0: "red", 1: "blue"},
            "model_config": {"anchors": model.anchors.tolist(), "num_classes": 2},
            "preprocessing": {"image_size": 32},
            "task": "Object-Detection",
        }
        training.torch.train(
            model,
            [torch.randn(2, 3, 32, 32)],
            optimizer,
            train_step=step,
            metadata=metadata,
            epochs=1,
            output=self.root / "tiny",
            verbose=False,
        )
        loaded = models.load(
            "torch/tiny-yolov2-voc", weights=self.root / "tiny", device="cpu"
        )
        self.assertEqual(loaded.names, {0: "red", 1: "blue"})
        self.assertEqual(
            list(loaded.transform_hook.processor.transforms[1].size), [32, 32]
        )
        self.assertEqual(
            len(loaded.predict(Image.new("RGB", (32, 32)), verbose=False)), 1
        )
        changed = models.load(
            "torch/tiny-yolov2-voc",
            weights=self.root / "tiny",
            image_size=64,
            class_names={0: "truck", 1: "bus"},
            device="cpu",
        )
        self.assertEqual(changed.names, {0: "truck", 1: "bus"})
        self.assertEqual(
            list(changed.transform_hook.processor.transforms[1].size), [64, 64]
        )

    def test_real_faster_rcnn_native_detection_loss(self):
        if importlib.util.find_spec("torchvision") is None:
            self.skipTest("Torchvision is unavailable")
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn

        model = fasterrcnn_mobilenet_v3_large_320_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=3,
            min_size=32,
            max_size=32,
            rpn_pre_nms_top_n_train=20,
            rpn_post_nms_top_n_train=10,
            box_batch_size_per_image=8,
        )
        images = [torch.rand(3, 32, 32) for _ in range(2)]
        targets = [
            {
                "boxes": torch.tensor([[2.0, 2.0, 14.0, 14.0]]),
                "labels": torch.tensor([1]),
            }
            for _ in images
        ]

        def step(model, batch, *, criterion, device):
            losses = model(*batch)
            return {
                "loss": sum(losses.values()),
                **losses,
                "num_samples": len(batch[0]),
            }

        report = training.torch.train(
            model,
            [(images, targets)],
            torch.optim.SGD(model.parameters(), lr=0.001),
            train_step=step,
            epochs=1,
            output=self.root / "fasterrcnn",
            verbose=False,
        )
        self.assertTrue(math.isfinite(report["history"]["train/loss"][0]))
        self.assertIn("train/loss_classifier", report["history"])


class TestLazyTrainingImports(unittest.TestCase):
    def test_import_without_torch_and_clear_missing_dependency_error(self):
        code = """import sys
sys.modules["torch"] = None
from klygo import training
from klygo.training.torch import train
assert sys.modules["torch"] is None
try:
    train(None, None, None)
except ImportError as error:
    assert "klygo[torch]" in str(error)
else:
    raise AssertionError("Missing dependency did not fail")
"""
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
