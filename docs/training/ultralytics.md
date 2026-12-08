# Ultralytics YOLO and YOLO-World

Return to the [training index](README.md). Use the recorded Ultralytics 8.3.200
training environment when reproducing the interruption/resume example. Native
`YOLO.train()` owns losses, optimizer, augmentation and checkpoint selection.

## Complete native YOLO training

Use the [YOLO dataset](data.md). The initial `.pt` contains pretrained weights and
graph; an architecture `.yaml` constructs a new random-initialized graph.

```python
from ultralytics import YOLO

native = YOLO("yolo11n.pt")
metrics = native.train(
    data="artifacts/datasets/detection/data.yaml", epochs=100,
    batch=16, imgsz=640, device=0, seed=42,
    project="artifacts/runs", name="ultralytics", exist_ok=False,
)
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

## Repository recipe and preserved resume checkpoint

The complete recipe below adds dataset fingerprint checks, native checkpoint
preservation before stripping, bounded planned interruption and reference test AP.

```bash
python -m examples.training.ultralytics_detection artifacts/datasets/detection artifacts/runs/ultralytics --epochs 2 --batch 2 --size 640 --device 0 --seed 42 --stop-after-epoch 1
python -m examples.training.ultralytics_detection artifacts/datasets/detection artifacts/runs/ultralytics --device 0 --resume artifacts/runs/ultralytics/weights/resumable_last.pt
python -m examples.training.ultralytics_detection --help
```

The first command stops intentionally after one complete epoch of a two-epoch
schedule. The second continues that native schedule. Do not mix native CLI and
example-managed resume metadata in the same run without preserving their files.
The example's `train()` returns a normalized report; native `.train()` has its
own result type.

## Weight directory

```text
artifacts/runs/ultralytics/
  args.yaml
  results.csv
  weights/best.pt
  weights/last.pt
  weights/resumable_last.pt     # repository recipe only
  training_manifest.json        # repository recipe only
  native_data.yaml               # repository recipe only
```

Native `.pt` embeds the model and names. Do not convert it to a generic Torch
state_dict while expecting the Ultralytics loader to rebuild it automatically.

## Reload weights and read the report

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

## Full recipe source

The listing below is synchronized with the [executable module](../../examples/training/ultralytics_detection.py). Run it through the CLI above from the repository root; imports
from `examples.training` are repository helpers, not public Klygo APIs.

```python
"""Native Ultralytics training, resumable snapshots and common test evaluation.

Validated with Ultralytics 8.3.200. Native best/last files remain unchanged;
resumable_last.pt preserves optimizer state before native final stripping.
"""

import argparse
import logging
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from klygo import files, models, reports
from examples.training._common import fingerprint, load_split, reference_evaluate


class PlannedInterruption(Exception):
    """Intentional interruption after a fully serialized native checkpoint."""


def train(
    source,
    output,
    *,
    initial="yolo11n.pt",
    epochs=100,
    batch=16,
    size=640,
    seed=42,
    device=0,
    resume=None,
    stop_after_epoch=None,
):
    source, output = files.path(source), files.path(output)
    dataset_hash = fingerprint(source)
    if resume is None and files.exists(output) and files.list_entries(output):
        raise FileExistsError(
            "Use a new run directory or explicitly resume a checkpoint"
        )
    if resume is not None:
        saved = files.load(output / "training_manifest.json", verbose=False)
        if saved["dataset_sha256"] != dataset_hash:
            raise ValueError("Resume dataset fingerprint differs from saved run")
    files.mkdir(output)
    data = files.load(source / "data.yaml", verbose=False)
    data["path"] = str(files.resolve(source))
    for split in ("train", "val", "test"):
        data[split] = str(files.resolve(source / "images" / split))
    files.save(output / "native_data.yaml", data, overwrite=True, verbose=False)
    manifest = {
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "pretrained": initial,
        "native_selection": "Ultralytics fitness on validation",
        "evaluation_protocol": {
            "evaluator": "pycocotools",
            "confidence": 0.001,
            "nms_iou": 0.5,
            "max_detections": 100,
            "crowd": "bbox-only/non-crowd",
        },
    }
    files.save(
        output / "training_manifest.json", manifest, overwrite=True, verbose=False
    )
    model = YOLO(str(resume) if resume is not None else initial)

    def preserve_resume(trainer):
        target = output / "weights" / "resumable_last.pt"
        temporary = output / "weights" / "resumable_last.tmp.pt"
        files.copy(trainer.last, temporary, overwrite=True)
        files.move(temporary, target, overwrite=True)
        if stop_after_epoch is not None and trainer.epoch + 1 >= stop_after_epoch:
            raise PlannedInterruption(
                "Native checkpoint saved; resume from weights/resumable_last.pt"
            )

    model.add_callback("on_model_save", preserve_resume)
    handler = logging.FileHandler(output / "train.log", encoding="utf-8")
    LOGGER.addHandler(handler)
    try:
        if resume is not None:
            model.train(resume=True)
        else:
            model.train(
                data=str(output / "native_data.yaml"),
                epochs=epochs,
                batch=batch,
                imgsz=size,
                seed=seed,
                device=device,
                workers=0,
                amp=False,
                plots=False,
                save_period=1,
                project=str(output.parent),
                name=output.name,
                exist_ok=True,
            )
    finally:
        LOGGER.removeHandler(handler)
        handler.close()
    detector = models.load(
        "ultralytics/yolo11n",
        weights=output / "weights" / "best.pt",
        device="cpu" if device == "cpu" else f"cuda:{device}",
    )
    native = YOLO(str(output / "weights" / "best.pt"))
    native.val(
        data=str(output / "native_data.yaml"),
        split="test",
        device=device,
        plots=False,
        project=str(output),
        name="native_test",
        exist_ok=True,
    )
    metrics, predictions = reference_evaluate(
        detector, load_split(source, "test"), detector.names
    )
    files.save(
        output / "test_metrics.json",
        {"metrics": metrics, "evaluation_protocol": manifest["evaluation_protocol"]},
        overwrite=True,
        verbose=False,
    )
    predictions.export(output / "test_predictions", overwrite=True)
    return reports.load(output, format="yolo")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--initial", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--stop-after-epoch", type=int)
    args = parser.parse_args()
    try:
        train(
            args.source,
            args.output,
            initial=args.initial,
            epochs=args.epochs,
            batch=args.batch,
            size=args.size,
            seed=args.seed,
            device=args.device,
            resume=args.resume,
            stop_after_epoch=args.stop_after_epoch,
        )
    except PlannedInterruption as error:
        print(error)


if __name__ == "__main__":
    main()
```
