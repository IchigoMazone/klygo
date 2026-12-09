"""Train native Faster R-CNN from a converted YOLO dataset using CocoDetection."""

import argparse

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.transforms import Compose, ToTensor

from klygo import files, training


def train_step(model, batch, *, criterion, device):
    """Convert native COCO annotations to Faster R-CNN training targets."""
    images, targets = [], []

    for image, annotations in batch:
        boxes = torch.tensor(
            [annotation["bbox"] for annotation in annotations],
            dtype=torch.float32,
            device=device,
        ).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]

        labels = torch.tensor(
            [annotation["category_id"] for annotation in annotations],
            dtype=torch.int64,
            device=device,
        )
        images.append(image.to(device))
        targets.append({"boxes": boxes, "labels": labels})

    losses = model(images, targets)
    return {**losses, "loss": sum(losses.values()), "num_samples": len(images)}


def main():
    """Read an existing COCO directory and train or resume a native detector."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="Converted COCO dataset root")
    parser.add_argument("output", help="Training run directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    torch.manual_seed(42)
    root = files.path(args.data)
    processor = Compose([ToTensor()])
    dataset = CocoDetection(
        root=str(root / "images"),
        annFile=str(root / "annotations/instances_train.json"),
        transform=processor,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        collate_fn=list,
        num_workers=0,
    )
    names = {cid: category["name"] for cid, category in dataset.coco.cats.items()}
    model_config = {"min_size": args.size, "max_size": args.size}
    metadata = {
        "backend": "Torchvision",
        "task": "Object-Detection",
        "model_id": "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
        "names": names,
        "model_config": model_config,
    }

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=max(names) + 1,
        **model_config,
    )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    report = training.torch.train(
        model,
        loader,
        optimizer,
        scheduler=scheduler,
        train_step=train_step,
        metadata=metadata,
        epochs=args.epochs,
        device=args.device,
        amp=args.amp,
        monitor="train/loss",
        mode="min",
        clip_grad=10.0,
        resume=args.resume,
        output=args.output,
    )
    print(report["best_metrics"])
    return report


if __name__ == "__main__":
    main()
