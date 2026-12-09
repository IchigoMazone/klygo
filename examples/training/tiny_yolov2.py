"""Train native Torch Tiny YOLOv2 using COCO files and the public Torch trainer."""

import argparse
from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.transforms import Compose, Resize, ToTensor

from klygo import files, models, training


def region_loss(logits, targets, anchors, size):
    """Anchor assignment, xy/wh regression, objectness BCE and class CE on logits."""
    batch, height, width, count, channels = logits.shape
    target = torch.zeros_like(logits)
    occupied = set()
    for b, objects in enumerate(targets):
        for box, cid in zip(objects["boxes"], objects["labels"]):
            center = (box[:2] + box[2:]) / 2 / size * logits.new_tensor([width, height])
            wh = (box[2:] - box[:2]) / size * logits.new_tensor([width, height])
            if torch.any(wh <= 0):
                raise ValueError("Training boxes must have positive area")
            cell = center.floor().long()
            col, row = int(cell[0]), int(cell[1])
            overlap = torch.minimum(anchors, wh).prod(-1)
            quality = overlap / (anchors.prod(-1) + wh.prod() - overlap)
            candidates = quality.argsort(descending=True).tolist()
            anchor = next(
                (a for a in candidates if (b, row, col, a) not in occupied), None
            )
            if anchor is None:
                raise ValueError(
                    "More objects occupy one grid cell than available anchors"
                )
            occupied.add((b, row, col, anchor))
            target[b, row, col, anchor, :2] = center - cell
            target[b, row, col, anchor, 2:4] = (wh / anchors[anchor]).log()
            target[b, row, col, anchor, 4] = 1
            target[b, row, col, anchor, 5 + int(cid)] = 1
    positive = target[..., 4].bool()
    objectness = F.binary_cross_entropy_with_logits(
        logits[..., 4], target[..., 4], reduction="none"
    )
    objectness = (objectness * torch.where(positive, 5.0, 0.5)).mean()
    if positive.any():
        xy = F.mse_loss(logits[..., :2][positive].sigmoid(), target[..., :2][positive])
        wh = F.mse_loss(logits[..., 2:4][positive], target[..., 2:4][positive])
        classes = F.cross_entropy(
            logits[..., 5:][positive], target[..., 5:][positive].argmax(-1)
        )
    else:
        xy = wh = classes = logits.sum() * 0
    return {"objectness": objectness, "xy": xy, "wh": wh, "classification": classes}


def train_step(model, batch, *, criterion, device, processor, category_ids, size):
    """Resize images and boxes together; map native categories to zero-based IDs."""
    images, targets = [], []
    for image, annotations in batch:
        width, height = image.size
        boxes = torch.tensor(
            [annotation["bbox"] for annotation in annotations],
            dtype=torch.float32,
            device=device,
        ).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes *= boxes.new_tensor([size / width, size / height] * 2)
        targets.append(
            {
                "boxes": boxes,
                "labels": torch.tensor(
                    [
                        category_ids[annotation["category_id"]]
                        for annotation in annotations
                    ],
                    dtype=torch.int64,
                    device=device,
                ),
            }
        )
        images.append(processor(image).to(device))
    logits = model(torch.stack(images))
    losses = region_loss(logits, targets, model.anchors, size)
    return {**losses, "loss": sum(losses.values()), "num_samples": len(images)}


def main():
    """Train/resume Tiny YOLOv2 from an existing converted COCO directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", help="Converted COCO dataset root")
    parser.add_argument("output", help="Training run directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    torch.manual_seed(42)
    root = files.path(args.data)
    dataset = CocoDetection(
        str(root / "images"), str(root / "annotations/instances_train.json")
    )
    category_ids = {cid: index for index, cid in enumerate(sorted(dataset.coco.cats))}
    names = {
        index: dataset.coco.cats[cid]["name"] for cid, index in category_ids.items()
    }
    processor = Compose([Resize((args.size, args.size), antialias=False), ToTensor()])
    loader = DataLoader(
        dataset, batch_size=args.batch, shuffle=True, collate_fn=list, num_workers=0
    )

    detector = models.load(
        "torch/tiny-yolov2-voc",
        weights=None,
        class_names=names,
        image_size=args.size,
        device="cpu",
    )
    model = detector.model
    metadata = {
        "backend": "PyTorch",
        "task": "Object-Detection",
        "model_id": "torch/tiny-yolov2-voc",
        "names": names,
        "model_config": {"anchors": model.anchors.tolist(), "num_classes": len(names)},
        "preprocessing": {"image_size": args.size},
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    step = partial(
        train_step, processor=processor, category_ids=category_ids, size=args.size
    )
    report = training.torch.train(
        model,
        loader,
        optimizer,
        scheduler=scheduler,
        train_step=step,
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
