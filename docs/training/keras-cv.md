# KerasCV: YOLOv8

Return to the [training index](README.md). Set the [Keras engine](keras.md#select-torch-or-tensorflow-before-import)
before importing KerasCV. Use native compile/fit, KerasCV's detector loss and
padded bbox targets. The full recipe below includes its explicit YOLOv8 backbone,
preprocessing, native losses, validation AP, CSV, checkpointing and resume.

## Complete training invocation

Use the [YOLO dataset](data.md). This execution-oriented example builds a small
native backbone from scratch. Loading its full `.keras` via the registered YOLOv8
wrapper preserves the architecture actually trained; it does not silently become
the pretrained medium preset named by the registry ID.

```python
from examples.training.keras_family import train

report = train(
    "artifacts/datasets/detection", "artifacts/runs/keras-cv",
    family="keras_cv", epochs=2, size=64,
    device="cuda:0", evaluate_test=False,
)
print(report["best_metrics"])
```

## CLI and optimizer resume

```bash
KERAS_BACKEND=torch python -m examples.training.keras_family artifacts/datasets/detection artifacts/runs/keras-cv --family keras_cv --epochs 1 --size 64 --device cuda:0 --skip-test
KERAS_BACKEND=torch python -m examples.training.keras_family artifacts/datasets/detection artifacts/runs/keras-cv --family keras_cv --epochs 2 --size 64 --device cuda:0 --resume artifacts/runs/keras-cv/last.keras
```

PowerShell sets the environment on a separate line. For a TensorFlow engine use
a fresh process, `KERAS_BACKEND=tensorflow` and `--device gpu:0`; that combination
is supported by the wrapper but is not new native GPU acceptance for this recipe.
`--help` exposes the actual repository CLI; KerasCV has no generic installed
`keras-cv train` command.

Native task loading may omit compile state. The recipe loads `compile=False`,
recreates the same optimizer/loss configuration, builds optimizer variables and
loads weights from the full `.keras` to restore optimizer slots. Use the same
size, dataset and class order. Preserve `training_state.json` with the model.

## Weight directory and reload

```text
artifacts/runs/keras-cv/
  initial.keras
  best.keras
  best.keras.json
  last.keras
  last.keras.json
  history.csv
  training_state.json
```

`initial.keras` records the constructed graph and random initialization; inference
prefers best. The recipe trains with batch size 2 and a fixed seed 42. It records
validation AP in `history.csv`; native fit alone does not create report files.

```python
from klygo import models, reports

run = "artifacts/runs/keras-cv"
detector = models.load("keras-cv/yolo-v8-m-pascalvoc", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="keras")
print(detector.names, report["best_metrics"])
```

The shared code's `keras_hub` branch is the separate [RetinaNet recipe](keras-hub.md).

## Full recipe source

Synchronized with the [executable module](../../examples/training/keras_family.py).
Shared evaluation and dataset helpers are listed in [recipe helpers](recipe-helpers.md).

```python
"""Native KerasCV YOLOv8 and KerasHub RetinaNet fit/checkpoint workflows.

Small native architectures keep the execution smoke test inexpensive. They do
not represent pretrained benchmark accuracy. Use KERAS_BACKEND before Python.
"""

import argparse
import numpy as np
import keras
from keras import ops
from klygo import files, models, reports
from examples.training._common import load_split, fingerprint, reference_evaluate
from examples.training.keras_detection import ValidationCheckpoint


def make_model(family, classes, size):
    if family == "keras_cv":
        import keras_cv

        backbone = keras_cv.models.YOLOV8Backbone(
            stackwise_channels=[16, 32, 64, 128],
            stackwise_depth=[1, 1, 1, 1],
            include_rescaling=True,
            input_shape=(size, size, 3),
        )
        model = keras_cv.models.YOLOV8Detector(
            backbone=backbone,
            num_classes=classes,
            bounding_box_format="xyxy",
            fpn_depth=1,
        )
        model.compile(
            optimizer=keras.optimizers.Adam(0.001),
            classification_loss="binary_crossentropy",
            box_loss="ciou",
            jit_compile=False,
        )
        return model, "keras-cv/yolo-v8-m-pascalvoc"
    if family != "keras_hub":
        raise ValueError("family must be keras_cv or keras_hub")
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
        num_classes=classes,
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
    return model, "keras-hub/retinanet-resnet50-fpn-coco"


def batch(frames, size, family):
    resize = keras.layers.Resizing(size, size)
    pixels, boxes, labels = [], [], []
    count = max(1, max(len(frame) for frame in frames))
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
    return np.stack(pixels), {
        "boxes": np.stack(boxes),
        "classes" if family == "keras_cv" else "labels": np.stack(labels),
    }


def train(
    source,
    output,
    *,
    family,
    epochs=2,
    size=64,
    device=None,
    resume=None,
    evaluate_test=True,
):
    output = files.path(output)
    if resume is None and files.exists(output) and files.list_entries(output):
        raise FileExistsError(
            "Use a new run directory or explicitly resume a checkpoint"
        )
    names = files.load(files.path(source) / "data.yaml", verbose=False)["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    state = {
        "epoch": 0,
        "best": None,
        "best_epoch": None,
        "image_size": size,
        "dataset_sha256": fingerprint(source),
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
        model, model_id = make_model(family, len(names), size)
        model.save(output / "initial.keras")
        weights = output / "initial.keras"
    else:
        # Register native classes before deserializing a full model and optimizer.
        if family == "keras_cv":
            import keras_cv
        else:
            import keras_hub
        model = keras.saving.load_model(resume, compile=False)
        if family == "keras_cv":
            model.compile(
                optimizer=keras.optimizers.Adam(0.001),
                classification_loss="binary_crossentropy",
                box_loss="ciou",
                jit_compile=False,
            )
        else:
            model.compile(
                optimizer=keras.optimizers.SGD(0.001, momentum=0.9), jit_compile=False
            )
        # Native tasks can omit/reset compile state; restore their optimizer
        # variables from the full checkpoint after rebuilding the same recipe.
        model.optimizer.build(model.trainable_variables)
        model.load_weights(resume)
        model_id = (
            "keras-cv/yolo-v8-m-pascalvoc"
            if family == "keras_cv"
            else "keras-hub/retinanet-resnet50-fpn-coco"
        )
        weights = resume
    options = {"image_size": [size, size]} if family == "keras_cv" else {}
    detector = models.load(
        model_id, weights=weights, class_names=names, device=device, **options
    )
    detector.model = model
    if keras.backend.backend() == "torch":
        model.to(device)
    validation = load_split(source, "val")
    callback = ValidationCheckpoint(detector, validation, names, output, state)
    model.fit(
        *batch(load_split(source, "train"), size, family),
        batch_size=2,
        validation_data=batch(validation, size, family),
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
    if evaluate_test:
        metrics, predictions = reference_evaluate(
            loaded, load_split(source, "test"), names
        )
        files.save(output / "test_metrics.json", metrics, overwrite=True, verbose=False)
        predictions.export(output / "test_predictions", overwrite=True)
    return reports.load(output, format="keras", best="mAP50-95")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--family", choices=("keras_cv", "keras_hub"), required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--resume")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    train(
        args.source,
        args.output,
        family=args.family,
        epochs=args.epochs,
        device=args.device,
        resume=args.resume,
        size=args.size,
        evaluate_test=not args.skip_test,
    )
```
