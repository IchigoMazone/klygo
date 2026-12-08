# KerasHub: RetinaNet

Return to the [training index](README.md). This recipe shares the complete
[family source](keras-cv.md#full-recipe-source), selecting its `keras_hub` branch.
That branch explicitly builds ResNet/RetinaNet, image converter, native preprocessor,
Huber and focal losses, optimizer and fit callbacks. It does not use YOLOv8 loss.
The constructed small model is for execution-oriented examples; it is not the
unchanged pretrained ResNet-50 benchmark backbone.

## Dataset and Python training

Use the [YOLO dataset](data.md) and select the [Keras engine](keras.md#select-torch-or-tensorflow-before-import)
before import. Native Hub preprocessors can require matching TensorFlow and
tensorflow-text even when using Torch; install supported native builds first.
The family example constructs the actual graph; no prior trained
weight file is required to start a random-initialized model.

```python
from examples.training.keras_family import train

report = train(
    "artifacts/datasets/detection", "artifacts/runs/keras-hub",
    family="keras_hub", epochs=2, size=64,
    device="cuda:0", evaluate_test=False,
)
print(report["best_metrics"])
```

## CLI and resume

```bash
KERAS_BACKEND=torch python -m examples.training.keras_family artifacts/datasets/detection artifacts/runs/keras-hub --family keras_hub --epochs 1 --size 64 --device cuda:0 --skip-test
KERAS_BACKEND=torch python -m examples.training.keras_family artifacts/datasets/detection artifacts/runs/keras-hub --family keras_hub --epochs 2 --size 64 --device cuda:0 --resume artifacts/runs/keras-hub/last.keras
```

These are repository CLI commands, not a generic `keras-hub train` command.
TensorFlow placement uses a fresh process/engine and `gpu:0`; current wrapper
support is distinct from recipe execution evidence. Read [validation](validation.md).
Resume must use the same compile recipe and restore optimizer variables from the
full `.keras`. The complete branch and callback sequence are shown in the shared
source, including native preprocessing and padded bbox targets.

## Weight directory and reload

```text
artifacts/runs/keras-hub/
  initial.keras
  best.keras
  best.keras.json
  last.keras
  last.keras.json
  history.csv
  training_state.json
```

Native full saves preserve the architecture actually trained, while sidecars
preserve class names and image size. `training_state.json` checks epoch/selection
state and dataset identity. This example selects best by reference validation AP.

```python
from klygo import models, reports

run = "artifacts/runs/keras-hub"
detector = models.load("keras-hub/retinanet-resnet50-fpn-coco", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="keras")
print(detector.names, report["best_metrics"])
```

KerasHub D-FINE uses a different matcher, native loss and target representation;
its [separate guide](dfine.md) includes background handling and patch requirements.
