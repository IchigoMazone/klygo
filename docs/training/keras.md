# Keras: Tiny YOLOv2

Return to the [training index](README.md). Use native `compile()` and `fit()`.
The complete recipe below includes the graph-backed training view, explicit region
loss/targets, validation AP, CSV/TensorBoard, full saves and optimizer resume.
It is not a generic Klygo training API or a full Darknet training schedule.

## Select Torch or TensorFlow before import

```python
import os
os.environ["KERAS_BACKEND"] = "torch"

from examples.training.keras_detection import train

report = train(
    "artifacts/datasets/detection", "artifacts/runs/keras",
    epochs=2, size=64, batch=2, seed=42,
    device="cpu", evaluate_test=False,
)
print(report["best_metrics"])
```

For TensorFlow use `KERAS_BACKEND=tensorflow` and native `gpu:0` placement at
creation; Torch accepts `cuda:0`. Install the chosen engine and compatible Keras.
Changing the variable after importing Keras does not switch engines: start a
fresh process/kernel. Do not run another session while changing global engine,
precision or device policy. JAX is not supported by these current wrappers.
Use the [YOLO dataset](data.md), with size a positive multiple of 32.

## CLI and resume

Linux/Colab shell:

```bash
KERAS_BACKEND=torch python -m examples.training.keras_detection artifacts/datasets/detection artifacts/runs/keras --epochs 1 --size 64 --batch 2 --seed 42 --device cuda:0 --skip-test
KERAS_BACKEND=torch python -m examples.training.keras_detection artifacts/datasets/detection artifacts/runs/keras --epochs 2 --size 64 --batch 2 --seed 42 --device cuda:0 --resume artifacts/runs/keras/last.keras
```

TensorFlow, with a separate run:

```bash
KERAS_BACKEND=tensorflow python -m examples.training.keras_detection artifacts/datasets/detection artifacts/runs/keras-tf --epochs 1 --size 64 --batch 2 --device gpu:0 --skip-test
KERAS_BACKEND=tensorflow python -m examples.training.keras_detection artifacts/datasets/detection artifacts/runs/keras-tf --epochs 2 --size 64 --batch 2 --device gpu:0 --resume artifacts/runs/keras-tf/last.keras
```

PowerShell: set `$env:KERAS_BACKEND='torch'` or `'tensorflow'`, then invoke the
same Python module without the leading environment assignment. `--epochs` is a
total target. `--help` lists the actual CLI. Keras does not have a universal
standalone detection-training CLI; these commands invoke the repository recipe.

## Weight directory and reload

```text
artifacts/runs/keras/
  args.yaml
  history.csv
  training_state.json
  best.keras
  best.keras.json
  last.keras
  last.keras.json
  logs/events.out.tfevents.*
```

The full native model contains the graph, detector weights and optimizer state;
sidecars retain class names and image size. `training_state.json` stores completed
epoch, selection state and dataset fingerprint. Save the detector, not only the
logits training view. Resume imports the registered loss/model classes and uses
the original dataset, size and optimizer recipe. A standalone `.weights.h5` is
not equivalent to a complete resumable run.

```python
from klygo import models, reports

run = "artifacts/runs/keras"
detector = models.load("keras/tiny-yolov2-voc", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="keras")
print(detector.names, report["best_metrics"])
```

See [KerasCV](keras-cv.md), [KerasHub RetinaNet](keras-hub.md),
[D-FINE](dfine.md), and [engine validation](validation.md) for their distinct
loss/target/checkpoint behavior.

## Full recipe source

Synchronized with the [executable module](../../examples/training/keras_detection.py).
Shared evaluation and dataset helpers are listed in [recipe helpers](recipe-helpers.md).

```python
"""Train Keras Tiny YOLOv2 with fit; native .keras checkpoints retain optimizer state.

A functional training view exposes the region logits consistently during both
training and validation. The saved Tiny YOLOv2 retains its native dense decoder.
Set KERAS_BACKEND before starting Python. No Klygo training API is introduced.
"""

import argparse
from contextlib import nullcontext
import numpy as np
import keras
from keras import ops
from klygo import files, models, reports
from examples.training._common import fingerprint, load_split, reference_evaluate


@keras.saving.register_keras_serializable(package="klygo_training_example")
class RegionLoss(keras.losses.Loss):
    """Objectness, cell-center, anchor-size and class loss on raw region logits."""

    def call(self, truth, prediction):
        positive = truth[..., 4]
        count = ops.maximum(ops.sum(positive), 1.0)
        objectness = ops.mean(
            ops.binary_crossentropy(truth[..., 4], prediction[..., 4], from_logits=True)
        )
        centers = ops.sum(
            ops.binary_crossentropy(
                truth[..., :2], prediction[..., :2], from_logits=True
            ),
            axis=-1,
        )
        sizes = ops.sum(ops.square(truth[..., 2:4] - prediction[..., 2:4]), axis=-1)
        classes = ops.categorical_crossentropy(
            truth[..., 5:], prediction[..., 5:], from_logits=True
        )
        return objectness + ops.sum(positive * (centers + sizes + classes)) / count


def encode(frames, anchors, size, classes):
    grid = size // 32
    pixels, labels = [], []
    resize = keras.layers.Resizing(size, size)
    for frame in frames:
        image = np.asarray(frame.image, dtype=np.float32)
        pixels.append(ops.convert_to_numpy(resize(image)) / 255.0)
        target = np.zeros((grid, grid, 5, 5 + classes), dtype=np.float32)
        width, height = frame.image_size
        for box, cid in zip(frame.boxes, frame.class_ids, strict=True):
            x1, y1, x2, y2 = (
                np.asarray(box, dtype=np.float32)
                / [width, height, width, height]
                * grid
            )
            center = np.asarray([(x1 + x2) / 2, (y1 + y2) / 2])
            wh = np.asarray([x2 - x1, y2 - y1])
            intersection = np.minimum(anchors, wh).prod(axis=1)
            overlap = intersection / (anchors.prod(axis=1) + wh.prod() - intersection)
            column, row = np.floor(center).astype(int)
            available = [
                anchor
                for anchor in np.argsort(-overlap)
                if target[row, column, anchor, 4] == 0
            ]
            if not available:
                raise ValueError("More objects occupy a cell than available anchors")
            anchor = available[0]
            target[row, column, anchor, :4] = [
                *list(center - [column, row]),
                *list(np.log(wh / anchors[anchor])),
            ]
            target[row, column, anchor, 4] = 1.0
            target[row, column, anchor, 5 + cid] = 1.0
        labels.append(target)
    return np.stack(pixels), np.stack(labels)


class ValidationCheckpoint(keras.callbacks.Callback):
    """Use reference validation AP and save the full native detector, not its view."""

    def __init__(self, detector, validation, names, output, state):
        super().__init__()
        self.detector, self.validation, self.names = detector, validation, names
        self.output, self.state = output, state

    def on_epoch_end(self, epoch, logs=None):
        metrics, _ = reference_evaluate(self.detector, self.validation, self.names)
        score = metrics["mAP50-95"]
        if score is None:
            raise ValueError(
                "Validation requires ground truth for checkpoint selection"
            )
        logs.update(metrics)
        improved = self.state["best"] is None or score > self.state["best"]
        self.state.update(epoch=epoch + 1)
        if improved:
            self.state.update(best=score, best_epoch=epoch + 1)
        for name in (["last", "best"] if improved else ["last"]):
            temporary = self.output / f"{name}.tmp.keras"
            target = self.output / f"{name}.keras"
            self.detector.model.save(temporary)
            files.move(temporary, target, overwrite=True)
            files.save(
                str(target) + ".json",
                {
                    "names": self.names,
                    "preprocessing": {"image_size": self.state["image_size"]},
                },
                overwrite=True,
                verbose=False,
            )
        files.save(
            self.output / "training_state.json",
            self.state,
            overwrite=True,
            verbose=False,
        )


def train(
    source,
    output,
    *,
    epochs=2,
    batch=2,
    size=64,
    seed=42,
    device=None,
    resume=None,
    evaluate_test=True,
):
    output = files.path(output)
    if files.exists(output) and files.list_entries(output) and resume is None:
        raise FileExistsError(
            "Use a new run directory or explicitly resume a checkpoint"
        )
    dataset_hash = fingerprint(source)
    names = files.load(files.path(source) / "data.yaml", verbose=False)["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    if set(names) != set(range(len(names))):
        raise ValueError("Training dataset class IDs must be contiguous from zero")
    state = {
        "epoch": 0,
        "best": None,
        "best_epoch": None,
        "dataset_sha256": dataset_hash,
        "image_size": size,
    }
    if resume is not None:
        state = files.load(output / "training_state.json", verbose=False)
        if state["dataset_sha256"] != dataset_hash or state["image_size"] != size:
            raise ValueError(
                "Resume dataset fingerprint or preprocessing differs from saved run"
            )
    files.mkdir(output)
    keras.utils.set_random_seed(seed)
    detector = models.load(
        "keras/tiny-yolov2-voc",
        weights=resume,
        class_names=names,
        image_size=size,
        device=device,
    )
    scope = (
        keras.device(str(device).replace("cuda", "gpu", 1))
        if keras.backend.backend() == "tensorflow" and device
        else nullcontext()
    )
    with scope:
        if resume is not None:
            detector.model = keras.saving.load_model(resume)
        native = detector.model
        if keras.backend.backend() == "torch":
            native.to(device)
        optimizer = (
            native.optimizer
            if resume is not None
            else keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, clipnorm=10.0)
        )
        loss = RegionLoss()
        native.compile(optimizer=optimizer, loss=loss, jit_compile=False)
        inputs = keras.Input((size, size, 3))
        logits = keras.layers.Reshape((size // 32, size // 32, 5, 5 + len(names)))(
            native.model(inputs)
        )
        view = keras.Model(inputs, logits)
        view.compile(optimizer=optimizer, loss=loss, jit_compile=False)
        anchors = ops.convert_to_numpy(native.anchors)
        train_data = encode(load_split(source, "train"), anchors, size, len(names))
        validation = load_split(source, "val")
        validation_data = encode(validation, anchors, size, len(names))
        callback = ValidationCheckpoint(detector, validation, names, output, state)
        config = {
            "seed": seed,
            "dataset_sha256": dataset_hash,
            "backend": keras.backend.backend(),
            "epochs": epochs,
            "batch": batch,
            "image_size": size,
            "pretrained": None,
            "optimizer": "SGD",
            "lr": 0.001,
            "momentum": 0.9,
            "scheduler": None,
            "ema": False,
            "evaluation_protocol": {
                "evaluator": "pycocotools",
                "confidence": 0.001,
                "nms_iou": 0.5,
                "max_detections": 100,
                "crowd": "bbox-only/non-crowd",
            },
        }
        files.save(output / "args.yaml", config, overwrite=True, verbose=False)
        view.fit(
            *train_data,
            validation_data=validation_data,
            batch_size=batch,
            epochs=epochs,
            initial_epoch=state["epoch"],
            shuffle=False,
            verbose=0,
            callbacks=[
                callback,
                keras.callbacks.CSVLogger(
                    str(output / "history.csv"), append=resume is not None
                ),
                keras.callbacks.TensorBoard(log_dir=str(output / "logs")),
            ],
        )
        iterations = int(ops.convert_to_numpy(optimizer.iterations))
    loaded = models.load(
        "keras/tiny-yolov2-voc",
        weights=output / "best.keras",
        device=device,
        image_size=size,
    )
    if evaluate_test:
        metrics, predictions = reference_evaluate(
            loaded, load_split(source, "test"), names
        )
        files.save(
            output / "test_metrics.json",
            {"metrics": metrics, "optimizer_iterations": iterations},
            overwrite=True,
            verbose=False,
        )
        predictions.export(output / "test_predictions", overwrite=True)
    return reports.load(output, format="keras", best="mAP50-95")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--resume")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    train(
        args.source,
        args.output,
        epochs=args.epochs,
        device=args.device,
        resume=args.resume,
        batch=args.batch,
        seed=args.seed,
        size=args.size,
        evaluate_test=not args.skip_test,
    )


if __name__ == "__main__":
    main()
```
