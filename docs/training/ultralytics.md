# Ultralytics YOLO and YOLO-World

Return to the [training index](README.md). Use the recorded Ultralytics 8.3.200
training environment when reproducing the interruption/resume example. Native
`YOLO.train()` owns losses, optimizer, augmentation and checkpoint selection.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Native YOLO data.yaml; no conversion or custom Dataset. |
| Initialization and training | Native YOLO.train(); .pt fine-tuning or .yaml random initialization. |
| Selection and artifacts | Native validation fitness selects best.pt; reports read results.csv. |


## Full runnable source

Use the [YOLO dataset](data.md). The initial `.pt` contains pretrained weights and
graph; an architecture `.yaml` constructs a new random-initialized graph.

```python
from ultralytics import YOLO

initial_weights = "yolo11n.pt"
train_options = {
    "data": "artifacts/datasets/detection/data.yaml",
    "epochs": 100,
    "batch": 16,
    "imgsz": 640,
    "device": 0,
    "seed": 42,
    "project": "artifacts/runs",
    "name": "ultralytics",
    "exist_ok": False,
}
native = YOLO(initial_weights)
metrics = native.train(**train_options)
print(metrics)
```

## Native CLI

```bash
yolo detect train model=yolo11n.pt data=artifacts/datasets/detection/data.yaml epochs=100 batch=16 imgsz=640 device=0 project=artifacts/runs name=ultralytics
yolo detect train model=artifacts/runs/ultralytics/weights/last.pt resume=True
```

Native resume applies to an interrupted full-state checkpoint. Finalization can
strip optimizer state; completed inference weights are not a guarantee of full
resume. Use new run names for new experiments.

## Resume

```python
from ultralytics import YOLO

native = YOLO("artifacts/runs/ultralytics/weights/last.pt")
metrics = native.train(resume=True)
```

This resumes an interrupted native full-state checkpoint. Completed training
may strip optimizer state, so an inference-only best.pt/last.pt cannot guarantee
resume. Do not add a Klygo train wrapper to change that native behavior.

## Weight directory

```text
artifacts/runs/ultralytics/
  args.yaml
  results.csv
  weights/best.pt
  weights/last.pt
```

Native `.pt` embeds the model and names. Do not convert it to a generic Torch
state_dict while expecting the Ultralytics loader to rebuild it automatically.

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/ultralytics"
detector = models.load("ultralytics/yolo11n", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="yolo")
print(detector.names, report["best_metrics"])
```

## YOLO-World boundary

YOLO-World has a separate native open-vocabulary trainer and dataset recipe.
Changing only `initial` in this closed-vocabulary YOLO example is not a full
YOLO-World training setup. Its historical T4 train/resume evidence is recorded in
[validation](validation.md); a general standalone World training recipe is not
bundled here. The same native run-directory loading rules apply once a compatible
World checkpoint exists. Use `ultralytics/yolov8s-worldv2` for that wrapper.

## Validation status

The Python/native yolo CLI calls are documented directly. Historical T4
evidence used 8.3.200 and interruption-specific diagnostics, not execution of
every full schedule shown here.
See [execution evidence](validation.md). This pass checks authored code and
contracts; it does not rerun every optional backend or establish accuracy.
