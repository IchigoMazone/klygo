"""Exercise the documented YOLO -> COCO -> native Faster R-CNN workflow."""

import importlib.util
import math
import sys
import tempfile
import unittest
from unittest.mock import patch

from klygo import datasets, files, models, reports


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "torchvision", "pycocotools")
    ),
    "Torchvision and pycocotools are optional",
)
class TestFasterRCNNExample(unittest.TestCase):
    def test_convert_train_resume_and_reload(self):
        import torch
        from torchvision.datasets import CocoDetection
        from torchvision.transforms import ToTensor
        from examples.training import faster_rcnn as recipe
        from examples.training.make_smoke_dataset import make_dataset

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
            native = CocoDetection(
                str(coco / "images"),
                str(coco / "annotations/instances_train.json"),
                transform=ToTensor(),
            )
            self.assertEqual(len(native), 4)
            self.assertTrue(any(not native[index][1] for index in range(len(native))))
            image, annotations = next(
                native[index] for index in range(len(native)) if native[index][1]
            )

            class Capture(torch.nn.Module):
                def forward(self, images, targets):
                    self.images, self.targets = images, targets
                    return {"loss_box_reg": torch.tensor(1.0, requires_grad=True)}

            capture = Capture()
            recipe.train_step(
                capture,
                [(image, annotations), (image, [])],
                criterion=None,
                device="cpu",
            )
            x, y, w, h = annotations[0]["bbox"]
            torch.testing.assert_close(
                capture.targets[0]["boxes"][0], torch.tensor([x, y, x + w, y + h])
            )
            self.assertEqual(
                capture.targets[0]["labels"].tolist(),
                [a["category_id"] for a in annotations],
            )
            self.assertEqual(tuple(capture.targets[1]["boxes"].shape), (0, 4))
            self.assertEqual(capture.targets[1]["labels"].dtype, torch.int64)

            run = root / "run"
            argv = [
                "faster-rcnn",
                str(coco),
                str(run),
                "--device",
                "cpu",
                "--size",
                "64",
                "--epochs",
                "1",
            ]
            with patch.object(sys, "argv", argv):
                first = recipe.main()
            self.assertEqual(len(first["history"]["epoch"]), 1)
            with patch.object(
                sys,
                "argv",
                argv[:-1] + ["2", "--resume", str(run / "weights/last.pth")],
            ):
                resumed = recipe.main()
            self.assertEqual(len(resumed["history"]["epoch"]), 2)
            self.assertTrue(
                all(math.isfinite(loss) for loss in resumed["history"]["train/loss"])
            )
            self.assertEqual(
                resumed["history"], reports.load(run, format="torch")["history"]
            )
            detector = models.load(
                "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
                weights=run,
                device="cpu",
            )
            self.assertEqual(detector.names, {1: "red_object", 2: "green_object"})
            self.assertEqual(detector.model.transform.min_size, (64,))
            prediction = detector.predict(
                str(coco / "images" / native.coco.imgs[native.ids[0]]["file_name"]),
                verbose=False,
            )
            self.assertEqual(len(prediction), 1)

    def test_tiny_yolov2_active_guide_train_resume_and_reload(self):
        import torch
        from examples.training import tiny_yolov2 as recipe
        from examples.training.make_smoke_dataset import make_dataset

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
            run = root / "run"
            argv = [
                "tiny-yolov2",
                str(coco),
                str(run),
                "--device",
                "cpu",
                "--size",
                "64",
                "--epochs",
                "1",
            ]
            with patch.object(sys, "argv", argv):
                recipe.main()
            with patch.object(
                sys,
                "argv",
                argv[:-1] + ["2", "--resume", str(run / "weights/last.pth")],
            ):
                resumed = recipe.main()
            self.assertEqual(len(resumed["history"]["epoch"]), 2)
            self.assertTrue(
                all(math.isfinite(loss) for loss in resumed["history"]["train/loss"])
            )
            checkpoint = torch.load(
                run / "weights/last.pth", map_location="cpu", weights_only=True
            )
            self.assertEqual(checkpoint["global_step"], 4)
            self.assertEqual(checkpoint["preprocessing"]["image_size"], 64)
            self.assertEqual(checkpoint["names"], {0: "red_object", 1: "green_object"})
            detector = models.load("torch/tiny-yolov2-voc", weights=run, device="cpu")
            self.assertEqual(detector.names, {0: "red_object", 1: "green_object"})
            self.assertEqual(
                len(
                    detector.predict(
                        str(next((coco / "images/train").glob("*.png"))), verbose=False
                    )
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
