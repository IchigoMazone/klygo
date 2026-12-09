# Keras: Tiny YOLOv2

Return to the [training index](README.md). The code calls native compile()/fit() directly and uses public dataset/metric APIs.

## Setup and dataset

Use the [YOLO dataset](data.md). datasets.load() reads each split directly.
This recipe materializes small datasets; use a native Keras data adapter for
large datasets. Class IDs are contiguous and zero-based; empty images remain
background samples. The tiny graphs here start from random weights.

## Full runnable source

Choose **one** of the two independent cells below in a fresh process/kernel.
Each sets KERAS_BACKEND before importing Keras, contains its own setup and calls
native fit(). CPU defaults are runnable without GPU; change Torch device to
cuda:0 or TensorFlow device to /GPU:0 before constructing the graph.

Validation selection uses public Klygo metrics.map_score (101-point AP across
IoU 0.50:0.95), with explicit score/NMS/clip/top processing. This replaces the
old example-only pycocotools helper; it is not labeled reference COCOeval.
Full-model saves retain native optimizer state and separate names/preprocessing.
The dictionary of input file hashes guards resume against changed data.

### Keras with Torch

```python
import os

os.environ["KERAS_BACKEND"] = "torch"
from klygo import datasets, metrics, postprocessing as post
import numpy as np
import keras
from keras import ops
from klygo import files, models, reports


@keras.saving.register_keras_serializable(package="klygo_training")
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
    pixels, labels = ([], [])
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
    return (np.stack(pixels), np.stack(labels))


class ValidationCheckpoint(keras.callbacks.Callback):

    def __init__(self, detector, validation, names, output, state):
        super().__init__()
        self.detector, self.validation = (detector, validation)
        self.names, self.output, self.state = (names, output, state)

    def on_epoch_end(self, epoch, logs=None):
        predictions = self.validation.copy()
        predictions.repredict(self.detector, threshold=0.001, verbose=False)
        post.compose(
            [post.threshold(0.001), post.nms(0.5), post.clip(), post.top(100)]
        )(predictions)
        values = metrics.map_score(predictions, self.validation)
        score = values["map"]
        if score is None or not np.isfinite(score):
            raise ValueError("Validation requires finite AP and ground truth")
        logs.update({"mAP50-95": score, "mAP50": values["map_50"]})
        improved = self.state["best"] is None or score > self.state["best"]
        self.state.update(epoch=epoch + 1)
        if improved:
            self.state.update(best=score, best_epoch=epoch + 1)
        metadata = {
            "names": self.names,
            "preprocessing": {"image_size": self.state["image_size"]},
        }
        for name in ["last", "best"] if improved else ["last"]:
            temporary = self.output / f"{name}.tmp.keras"
            target = self.output / f"{name}.keras"
            self.detector.model.save(temporary)
            files.move(temporary, target, overwrite=True)
            files.save(str(target) + ".json", metadata, overwrite=True, verbose=False)
        files.save(
            self.output / "training_state.json",
            self.state,
            overwrite=True,
            verbose=False,
        )


source = "artifacts/datasets/detection"
output = "artifacts/runs/keras"
epochs, batch, size, seed = (2, 2, 64, 42)
device = "cpu"
resume = None
output = files.path(output)
if files.exists(output) and files.list_entries(output) and (resume is None):
    raise FileExistsError("Use a new run directory or explicitly resume a checkpoint")
dataset_hash = {
    str(files.relative(path, source)): files.hash(path)
    for path in files.find(source, "*", recursive=True)
    if files.is_file(path) and files.extension(path) != ".cache"
}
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
if resume is not None:
    detector.model = keras.saving.load_model(resume)
native = detector.model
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
train_data = encode(
    datasets.load(
        source, images_dir="images/train", labels_dir="labels/train", verbose=False
    ),
    anchors,
    size,
    len(names),
)
validation = datasets.load(
    source, images_dir="images/val", labels_dir="labels/val", verbose=False
)
validation_data = encode(validation, anchors, size, len(names))
callback = ValidationCheckpoint(detector, validation, names, output, state)
config = {
    "seed": seed,
    "dataset_sha256": dataset_hash,
    "backend": "torch",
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
        "evaluator": "klygo.metrics.map_score",
        "confidence": 0.001,
        "nms_iou": 0.5,
        "max_detections": 100,
        "crowd": "bbox-only/non-crowd",
    },
}
files.save(output / "args.yaml", config, overwrite=True, verbose=False)
history = view.fit(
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
report = reports.load(output, format="keras", best="mAP50-95")
print(report["best_metrics"])
```


### Keras with TensorFlow

```python
import os

os.environ["KERAS_BACKEND"] = "tensorflow"
from klygo import datasets, metrics, postprocessing as post
import numpy as np
import keras
from keras import ops
from klygo import files, models, reports


@keras.saving.register_keras_serializable(package="klygo_training")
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
    pixels, labels = ([], [])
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
    return (np.stack(pixels), np.stack(labels))


class ValidationCheckpoint(keras.callbacks.Callback):

    def __init__(self, detector, validation, names, output, state):
        super().__init__()
        self.detector, self.validation = (detector, validation)
        self.names, self.output, self.state = (names, output, state)

    def on_epoch_end(self, epoch, logs=None):
        predictions = self.validation.copy()
        predictions.repredict(self.detector, threshold=0.001, verbose=False)
        post.compose(
            [post.threshold(0.001), post.nms(0.5), post.clip(), post.top(100)]
        )(predictions)
        values = metrics.map_score(predictions, self.validation)
        score = values["map"]
        if score is None or not np.isfinite(score):
            raise ValueError("Validation requires finite AP and ground truth")
        logs.update({"mAP50-95": score, "mAP50": values["map_50"]})
        improved = self.state["best"] is None or score > self.state["best"]
        self.state.update(epoch=epoch + 1)
        if improved:
            self.state.update(best=score, best_epoch=epoch + 1)
        metadata = {
            "names": self.names,
            "preprocessing": {"image_size": self.state["image_size"]},
        }
        for name in ["last", "best"] if improved else ["last"]:
            temporary = self.output / f"{name}.tmp.keras"
            target = self.output / f"{name}.keras"
            self.detector.model.save(temporary)
            files.move(temporary, target, overwrite=True)
            files.save(str(target) + ".json", metadata, overwrite=True, verbose=False)
        files.save(
            self.output / "training_state.json",
            self.state,
            overwrite=True,
            verbose=False,
        )


source = "artifacts/datasets/detection"
output = "artifacts/runs/keras"
epochs, batch, size, seed = (2, 2, 64, 42)
device = "/CPU:0"
resume = None
output = files.path(output)
if files.exists(output) and files.list_entries(output) and (resume is None):
    raise FileExistsError("Use a new run directory or explicitly resume a checkpoint")
dataset_hash = {
    str(files.relative(path, source)): files.hash(path)
    for path in files.find(source, "*", recursive=True)
    if files.is_file(path) and files.extension(path) != ".cache"
}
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
with keras.device(device):
    if resume is not None:
        detector.model = keras.saving.load_model(resume)
    native = detector.model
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
    train_data = encode(
        datasets.load(
            source, images_dir="images/train", labels_dir="labels/train", verbose=False
        ),
        anchors,
        size,
        len(names),
    )
    validation = datasets.load(
        source, images_dir="images/val", labels_dir="labels/val", verbose=False
    )
    validation_data = encode(validation, anchors, size, len(names))
    callback = ValidationCheckpoint(detector, validation, names, output, state)
    config = {
        "seed": seed,
        "dataset_sha256": dataset_hash,
        "backend": "tensorflow",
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
            "evaluator": "klygo.metrics.map_score",
            "confidence": 0.001,
            "nms_iou": 0.5,
            "max_detections": 100,
            "crowd": "bbox-only/non-crowd",
        },
    }
    files.save(output / "args.yaml", config, overwrite=True, verbose=False)
    history = view.fit(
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
report = reports.load(output, format="keras", best="mAP50-95")
print(report["best_metrics"])
```

## Resume

Set resume to the full last.keras path in the selected cell, keep the same
run/dataset/image size/class order, and increase total epochs. Native optimizer
state is restored before fit(initial_epoch=state["epoch"], epochs=epochs).
Do not execute the other engine's cell in the same process or reuse its run.

## Weight directory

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

## Reload and reports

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


## Validation status

Both independent cells above were executed on local CPU with size 64 and
synthetic YOLO data. Torch and TensorFlow each completed native fit for epoch
one, resumed to epoch two, restored optimizer iterations from 2 to 4, produced
two report epochs and reloaded the run for managed prediction with the saved
class names. The public Klygo AP callback ran in both engines. GPU/AMP and full
accuracy/convergence were not tested. See [validation](validation.md).
