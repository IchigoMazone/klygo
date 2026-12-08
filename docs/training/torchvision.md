# Torchvision: Faster R-CNN MobileNet V3

Return to the [training index](README.md). The executable recipe shares the
[complete Torch optimization loop](torch.md#full-recipe-source), with the
`torchvision` branch using the detector's native training loss dictionary.
It does not replace Faster R-CNN's loss with the Tiny YOLOv2 region loss.

## Setup, dataset and full training call

Use the same Torch/pycocotools/TensorBoard environment and [YOLO dataset](data.md).
The example offsets foreground IDs by one because Torchvision reserves class 0
for background. Its saved names retain native foreground IDs 1 and 2.

```python
from examples.training.torch_detection import train

report = train(
    "artifacts/datasets/detection", "artifacts/runs/torchvision",
    backend="torchvision", epochs=2, size=320, batch=2, seed=42,
    device="cuda:0", workers=2, amp=True, evaluate_test=False,
)
print(report["best_metrics"])
```

The graph/pretrained initialization and custom head are built by the checked-out
Torchvision wrapper; the optimization code, Dataset/DataLoader, native loss call,
validation and checkpoint writes are shown in the shared full source. Each backend
has its own run directory and full checkpoint architecture/preprocessing metadata.

## CLI and native resume

```bash
python -m examples.training.torch_detection artifacts/datasets/detection artifacts/runs/torchvision --backend torchvision --epochs 1 --size 320 --batch 2 --device cuda:0 --amp --skip-test
python -m examples.training.torch_detection artifacts/datasets/detection artifacts/runs/torchvision --backend torchvision --epochs 2 --size 320 --batch 2 --device cuda:0 --amp --resume artifacts/runs/torchvision/weights/last.pth
python -m examples.training.torch_detection --help
```

Torchvision does not supply a universal installed `torchvision train` command.
These are repository example commands. Use `--device cpu` and omit `--amp` for CPU.

## Weight directory

```text
artifacts/runs/torchvision/
  args.yaml
  results.csv
  train.log
  weights/best.pth
  weights/last.pth
  logs/events.out.tfevents.*
```

The full checkpoint has the same training-state keys as the [Torch guide](torch.md#weight-directory-and-resume).
Resume requires the original dataset fingerprint, class ordering and compatible
architecture. Report parsing uses `torch`, not a fabricated `torchvision` format.

## Reload weights and read the report

```python
from klygo import models, reports

run = "artifacts/runs/torchvision"
detector = models.load("torchvision/faster-rcnn-mobilenet-v3-large-320-fpn", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="torch")
print(detector.names, report["best_metrics"])
```
