# Torch: Tiny YOLOv2 from a YOLO dataset

Return to the [training index](README.md). This active recipe uses the official
[training.torch.train API](api/train.md). The old `torch_detection.py` module
remains inactive and is retained only as reference.

## Setup and dataset

Install a compatible Torch/Torchvision build and pycocotools:

```bash
python -m pip install -e ".[torch,training-reports]"
python -m pip install pycocotools
```

Convert the [YOLO dataset](data.md) once into a fresh COCO directory:

```python
from klygo import datasets

datasets.convert(
    source="dataset",
    target="artifacts/datasets/coco",
    src_format="yolo",
    dst_format="coco",
    mode="preserve",
)
```

Native CocoDetection reads images and annotations directly. The train step maps
COCO category IDs to zero-based Torch class IDs and resizes boxes with images.
Empty annotations remain background samples. Tiny YOLOv2 has no background
class slot: all saved names are foreground IDs starting at zero.

## Full runnable source

The Python example explicitly constructs the model and loader. Metadata is a
separate dict describing the actual anchors, head and preprocessing. The caller
owns the native model, loader, loss and optimizer; the trainer owns updates and
checkpoint state. This small region loss is an execution recipe, not a complete
Darknet training schedule. It errors rather than silently discarding more than
five objects assigned to the same grid cell.

The native graph is created with random weights. This example does not download
pretrained Tiny YOLOv2 weights, evaluate validation mAP, or imply convergence.
Best is selected by training loss. Use a held-out evaluator for model selection.

```python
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


data = "artifacts/datasets/coco"
output = "artifacts/runs/torch"
epochs, batch, size = 10, 2, 416
device = "cuda:0" if torch.cuda.is_available() else "cpu"
amp = device.startswith("cuda")
resume = None

torch.manual_seed(42)
root = files.path(data)
dataset = CocoDetection(
    str(root / "images"), str(root / "annotations/instances_train.json")
)
category_ids = {cid: index for index, cid in enumerate(sorted(dataset.coco.cats))}
names = {index: dataset.coco.cats[cid]["name"] for cid, index in category_ids.items()}
processor = Compose([Resize((size, size), antialias=False), ToTensor()])
loader = DataLoader(
    dataset, batch_size=batch, shuffle=True, collate_fn=list, num_workers=0
)
detector = models.load(
    "torch/tiny-yolov2-voc",
    weights=None,
    class_names=names,
    image_size=size,
    device="cpu",
)
model = detector.model
metadata = {
    "backend": "PyTorch",
    "task": "Object-Detection",
    "model_id": "torch/tiny-yolov2-voc",
    "names": names,
    "model_config": {"anchors": model.anchors.tolist(), "num_classes": len(names)},
    "preprocessing": {"image_size": size},
}
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
step = partial(train_step, processor=processor, category_ids=category_ids, size=size)
report = training.torch.train(
    model,
    loader,
    optimizer,
    scheduler=scheduler,
    train_step=step,
    metadata=metadata,
    epochs=epochs,
    device=device,
    amp=amp,
    monitor="train/loss",
    mode="min",
    clip_grad=10.0,
    resume=resume,
    output=output,
)
print(report["best_metrics"])
```

## Resume

Set resume to the original run's weights/last.pth and epochs to the desired
total. Recreate the same native graph, loader, optimizer and scheduler, then
call training.torch.train(..., resume=resume). Keep the dataset and class order
unchanged; caller-owned datasets are not fingerprinted by the generic trainer.
For CPU, use device="cpu" and amp=False.

## Weight directory

```text
artifacts/runs/torch/
  args.yaml
  results.csv
  train.log
  weights/best.pth
  weights/last.pth
  tensorboard/          # events only when TensorBoard is available
```

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/torch"
detector = models.load("torch/tiny-yolov2-voc", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="torch")
print(detector.names, report["best_metrics"])
```

## Validation status

The actual Python source printed above was executed directly on CPU at size 64:
epoch-one training, full-state resume to epoch two, report history, checkpoint
names and inference reload/prediction passed. No example CLI was used. The
single Torch optimization loop is training.torch.train(). GPU/AMP, the default
image size, convergence and validation mAP were not checked in this run.
See [execution evidence](validation.md).
