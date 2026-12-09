# Torchvision: Faster R-CNN from a YOLO dataset

Return to the [training index](README.md). This active example uses the official
[training.torch.train API](api/train.md), native CocoDetection and DataLoader.
No custom Dataset class or datasets.load() is needed. The older
`torch_detection.py` recipe remains inactive.

## Setup and dataset

Install compatible Torch/Torchvision and pycocotools:

```bash
python -m pip install -e ".[torchvision,training-reports]"
python -m pip install pycocotools
```

Use the [YOLO layout](data.md), including data.yaml and images/labels split
folders. Convert once into a fresh destination; do not repeat this on resume:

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

CocoDetection reads images/ and annotations/instances_train.json directly.
The converter writes foreground IDs starting at 1, so do not add another offset.
The step converts pixel xywh boxes to xyxy and retains empty background targets.
Metadata is a separate dict passed into the trainer. Images use ToTensor; the
native detector owns resizing and normalization. Checkpoints preserve resize
configuration and class names for inference reload.

## Full runnable source

The [example](../../examples/training/faster_rcnn.py) initializes random weights,
with no downloads. It trains on the train split and chooses best by train/loss;
it does not evaluate validation mAP or demonstrate convergence. Use a separate
validation callback and val_loader for model selection on held-out data.

```python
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


data = "artifacts/datasets/coco"
output = "artifacts/runs/faster-rcnn"
epochs, batch, size = 10, 2, 320
device = "cuda:0" if torch.cuda.is_available() else "cpu"
amp = device.startswith("cuda")
resume = None

torch.manual_seed(42)
root = files.path(data)
processor = Compose([ToTensor()])
dataset = CocoDetection(
    root=str(root / "images"),
    annFile=str(root / "annotations/instances_train.json"),
    transform=processor,
)
loader = DataLoader(
    dataset,
    batch_size=batch,
    shuffle=True,
    collate_fn=list,
    num_workers=0,
)
names = {cid: category["name"] for cid, category in dataset.coco.cats.items()}
model_config = {"min_size": size, "max_size": size}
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

## Fine-tuning

For a new run starting from COCO pretrained weights, replace model construction
with the following before creating the optimizer:

```python
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

model = fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT", **model_config)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, max(names) + 1)
```

This downloads native weights and starts new optimizer state. Unlike resume,
it does not restore the former run. The random-weight example's reload check
does not certify this pretrained graph's checkpoint round-trip.

## Weight directory

```text
artifacts/runs/faster-rcnn/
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

run = "artifacts/runs/faster-rcnn"
detector = models.load(
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn", weights=run, device="cpu"
)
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
