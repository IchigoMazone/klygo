# KerasHub: RetinaNet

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

Install compatible keras-hub and its TensorFlow/tensorflow-text preprocessing dependencies in the chosen engine environment.

### Keras with Torch

```python
import os

os.environ["KERAS_BACKEND"] = "torch"
from klygo import datasets, metrics, postprocessing as post
import numpy as np
import keras
from keras import ops
from klygo import files, models, reports


def batch(frames, size):
    resize = keras.layers.Resizing(size, size)
    pixels, boxes, labels = ([], [], [])
    count = max(1, max((len(frame) for frame in frames)))
    for frame in frames:
        pixels.append(
            ops.convert_to_numpy(resize(np.asarray(frame.image, dtype=np.float32)))
        )
        width, height = frame.image_size
        coordinates = np.full((count, 4), -1.0, dtype=np.float32)
        classes = np.full(count, -1.0, dtype=np.float32)
        if len(frame):
            coordinates[: len(frame)] = np.asarray(frame.boxes) * (
                [size / width, size / height] * 2
            )
            classes[: len(frame)] = frame.class_ids
        boxes.append(coordinates)
        labels.append(classes)
    return (np.stack(pixels), {"boxes": np.stack(boxes), "labels": np.stack(labels)})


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
output = "artifacts/runs/keras-hub"
epochs, size = (2, 64)
device = "cpu"
resume = None
output = files.path(output)
if resume is None and files.exists(output) and files.list_entries(output):
    raise FileExistsError("Use a new run directory or explicitly resume a checkpoint")
names = files.load(files.path(source) / "data.yaml", verbose=False)["names"]
names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
state = {
    "epoch": 0,
    "best": None,
    "best_epoch": None,
    "image_size": size,
    "dataset_sha256": {
        str(files.relative(path, source)): files.hash(path)
        for path in files.find(source, "*", recursive=True)
        if files.is_file(path) and files.extension(path) != ".cache"
    },
}
if resume is not None:
    saved = files.load(output / "training_state.json", verbose=False)
    if (
        saved["dataset_sha256"] != state["dataset_sha256"]
        or saved["image_size"] != size
    ):
        raise ValueError("Resume dataset or preprocessing differs from saved run")
    state = saved
files.mkdir(output)
keras.utils.set_random_seed(42)
if resume is None:
    import keras_hub

    encoder = keras_hub.models.ResNetBackbone(
        input_conv_filters=[64],
        input_conv_kernel_sizes=[7],
        stackwise_num_filters=[64, 128, 256, 512],
        stackwise_num_blocks=[1, 1, 1, 1],
        stackwise_num_strides=[1, 2, 2, 2],
        block_type="basic_block",
        image_shape=(size, size, 3),
    )
    backbone = keras_hub.models.RetinaNetBackbone(
        encoder, min_level=3, max_level=7, use_p5=True, image_shape=(size, size, 3)
    )
    converter = keras_hub.layers.RetinaNetImageConverter(
        image_size=(size, size),
        scale=1.0 / 255,
        crop_to_aspect_ratio=False,
        bounding_box_format="xyxy",
    )
    processor = keras_hub.models.RetinaNetObjectDetectorPreprocessor(
        image_converter=converter
    )
    model = keras_hub.models.RetinaNetObjectDetector(
        backbone,
        num_classes=len(names),
        bounding_box_format="xyxy",
        preprocessor=processor,
        pre_logits_num_conv_layers=1,
    )
    model.compile(
        optimizer=keras.optimizers.SGD(0.001, momentum=0.9),
        box_loss=keras.losses.Huber(reduction="sum"),
        classification_loss=keras.losses.BinaryFocalCrossentropy(
            from_logits=True, reduction="sum"
        ),
        jit_compile=False,
    )
    model_id = "keras-hub/retinanet-resnet50-fpn-coco"
    model.save(output / "initial.keras")
    weights = output / "initial.keras"
else:
    import keras_hub

    model = keras.saving.load_model(resume, compile=False)
    model.compile(
        optimizer=keras.optimizers.SGD(0.001, momentum=0.9), jit_compile=False
    )
    model.optimizer.build(model.trainable_variables)
    model.load_weights(resume)
    model_id = "keras-hub/retinanet-resnet50-fpn-coco"
    weights = resume
options = {}
detector = models.load(
    model_id, weights=weights, class_names=names, device=device, **options
)
detector.model = model
model.to(device)
validation = datasets.load(
    source, images_dir="images/val", labels_dir="labels/val", verbose=False
)
callback = ValidationCheckpoint(detector, validation, names, output, state)
history = model.fit(
    *batch(
        datasets.load(
            source, images_dir="images/train", labels_dir="labels/train", verbose=False
        ),
        size,
    ),
    batch_size=2,
    validation_data=batch(validation, size),
    epochs=epochs,
    initial_epoch=state["epoch"],
    verbose=0,
    callbacks=[
        callback,
        keras.callbacks.CSVLogger(
            str(output / "history.csv"), append=resume is not None
        ),
    ],
)
loaded = models.load(
    model_id, weights=output / "best.keras", class_names=names, device=device, **options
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


def batch(frames, size):
    resize = keras.layers.Resizing(size, size)
    pixels, boxes, labels = ([], [], [])
    count = max(1, max((len(frame) for frame in frames)))
    for frame in frames:
        pixels.append(
            ops.convert_to_numpy(resize(np.asarray(frame.image, dtype=np.float32)))
        )
        width, height = frame.image_size
        coordinates = np.full((count, 4), -1.0, dtype=np.float32)
        classes = np.full(count, -1.0, dtype=np.float32)
        if len(frame):
            coordinates[: len(frame)] = np.asarray(frame.boxes) * (
                [size / width, size / height] * 2
            )
            classes[: len(frame)] = frame.class_ids
        boxes.append(coordinates)
        labels.append(classes)
    return (np.stack(pixels), {"boxes": np.stack(boxes), "labels": np.stack(labels)})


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
output = "artifacts/runs/keras-hub"
epochs, size = (2, 64)
device = "/CPU:0"
resume = None
output = files.path(output)
if resume is None and files.exists(output) and files.list_entries(output):
    raise FileExistsError("Use a new run directory or explicitly resume a checkpoint")
names = files.load(files.path(source) / "data.yaml", verbose=False)["names"]
names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
state = {
    "epoch": 0,
    "best": None,
    "best_epoch": None,
    "image_size": size,
    "dataset_sha256": {
        str(files.relative(path, source)): files.hash(path)
        for path in files.find(source, "*", recursive=True)
        if files.is_file(path) and files.extension(path) != ".cache"
    },
}
if resume is not None:
    saved = files.load(output / "training_state.json", verbose=False)
    if (
        saved["dataset_sha256"] != state["dataset_sha256"]
        or saved["image_size"] != size
    ):
        raise ValueError("Resume dataset or preprocessing differs from saved run")
    state = saved
files.mkdir(output)
keras.utils.set_random_seed(42)
with keras.device(device):
    if resume is None:
        import keras_hub

        encoder = keras_hub.models.ResNetBackbone(
            input_conv_filters=[64],
            input_conv_kernel_sizes=[7],
            stackwise_num_filters=[64, 128, 256, 512],
            stackwise_num_blocks=[1, 1, 1, 1],
            stackwise_num_strides=[1, 2, 2, 2],
            block_type="basic_block",
            image_shape=(size, size, 3),
        )
        backbone = keras_hub.models.RetinaNetBackbone(
            encoder, min_level=3, max_level=7, use_p5=True, image_shape=(size, size, 3)
        )
        converter = keras_hub.layers.RetinaNetImageConverter(
            image_size=(size, size),
            scale=1.0 / 255,
            crop_to_aspect_ratio=False,
            bounding_box_format="xyxy",
        )
        processor = keras_hub.models.RetinaNetObjectDetectorPreprocessor(
            image_converter=converter
        )
        model = keras_hub.models.RetinaNetObjectDetector(
            backbone,
            num_classes=len(names),
            bounding_box_format="xyxy",
            preprocessor=processor,
            pre_logits_num_conv_layers=1,
        )
        model.compile(
            optimizer=keras.optimizers.SGD(0.001, momentum=0.9),
            box_loss=keras.losses.Huber(reduction="sum"),
            classification_loss=keras.losses.BinaryFocalCrossentropy(
                from_logits=True, reduction="sum"
            ),
            jit_compile=False,
        )
        model_id = "keras-hub/retinanet-resnet50-fpn-coco"
        model.save(output / "initial.keras")
        weights = output / "initial.keras"
    else:
        import keras_hub

        model = keras.saving.load_model(resume, compile=False)
        model.compile(
            optimizer=keras.optimizers.SGD(0.001, momentum=0.9), jit_compile=False
        )
        model.optimizer.build(model.trainable_variables)
        model.load_weights(resume)
        model_id = "keras-hub/retinanet-resnet50-fpn-coco"
        weights = resume
    options = {}
    detector = models.load(
        model_id, weights=weights, class_names=names, device=device, **options
    )
    detector.model = model
    validation = datasets.load(
        source, images_dir="images/val", labels_dir="labels/val", verbose=False
    )
    callback = ValidationCheckpoint(detector, validation, names, output, state)
    history = model.fit(
        *batch(
            datasets.load(
                source,
                images_dir="images/train",
                labels_dir="labels/train",
                verbose=False,
            ),
            size,
        ),
        batch_size=2,
        validation_data=batch(validation, size),
        epochs=epochs,
        initial_epoch=state["epoch"],
        verbose=0,
        callbacks=[
            callback,
            keras.callbacks.CSVLogger(
                str(output / "history.csv"), append=resume is not None
            ),
        ],
    )
    loaded = models.load(
        model_id,
        weights=output / "best.keras",
        class_names=names,
        device=device,
        **options,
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

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/keras-hub"
detector = models.load(
    "keras-hub/retinanet-resnet50-fpn-coco", weights=run, device="cpu"
)
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="keras")
print(detector.names, report["best_metrics"])
```

KerasHub D-FINE uses a different matcher, native loss and target representation;
its [separate guide](dfine.md) includes background handling and patch requirements.


## Validation status

Both engine cells pass syntax and API-contract checks, including explicit
placement and no Torch .to() in the TensorFlow cell. KerasCV/KerasHub optional
dependencies and full model fit/resume were not re-executed locally in this
revision. Earlier T4 evidence remains separate; it does not certify these new
cells or every engine configuration. See [validation](validation.md).
