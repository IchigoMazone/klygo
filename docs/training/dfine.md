# KerasHub D-FINE: native fit and background targets

Return to the [training index](README.md). D-FINE has native matcher/loss bugs on
empty/mixed targets in the reviewed stock KerasHub revisions. Apply the explicit
reviewed patch **before importing KerasHub**, then start a fresh training process.
The patch is not silently installed by model loading and rejects unknown source
hashes. See [patch acceptance](validation.md#d-fine-background-training-fix).

```bash
python -m examples.training.patch_keras_hub_dfine
```

KerasHub image preprocessors in these releases also require importable TensorFlow
and tensorflow-text, even with the Torch engine. Use compatible builds in a
supported Linux/Python environment. The local Windows execution stopped at this
native dependency check before fit; it is not counted as new CPU acceptance.

The code below is a complete reference fit/save/resume workflow using the same
small native builder and normalized center_xywh target encoding as the verified
probe. It is random-initialized, with a fixed 128-pixel graph and denoising off;
it is not a reproduction of pretrained D-FINE Nano training. Unlike the existing
probe, this newly assembled multi-epoch recipe has not been executed on T4.

## Complete native Python recipe

Use the [YOLO dataset](data.md). Choose one complete cell in a fresh kernel;
it sets KERAS_BACKEND before importing Keras. Change cpu to cuda:0 for Torch
or /CPU:0 to /GPU:0 for TensorFlow before constructing/loading the graph. This recipe
materializes data for clarity; use a native PyDataset/data adapter for larger data.
All-background images retain padded label -1; no fake foreground box is inserted.

### Keras with Torch

```python
import os

os.environ["KERAS_BACKEND"] = "torch"
import keras
import keras_hub
import tensorflow_text
import numpy as np
from keras import ops
from klygo import datasets, files


def make_model(classes):
    """Build a small native detector without downloading pretrained weights."""
    encoder = keras_hub.models.HGNetV2Backbone(
        stem_channels=[3, 16, 16],
        stackwise_stage_filters=[
            [16, 16, 64, 1, 3, 3],
            [64, 32, 256, 1, 3, 3],
            [256, 64, 512, 2, 3, 5],
            [512, 128, 1024, 1, 3, 5],
        ],
        apply_downsample=[False, True, True, True],
        use_lightweight_conv_block=[False, False, True, True],
        depths=[1, 1, 2, 1],
        hidden_sizes=[64, 256, 512, 1024],
        embedding_size=16,
        use_learnable_affine_block=True,
        hidden_act="relu",
        image_shape=(128, 128, 3),
        out_features=["stage3", "stage4"],
    )
    backbone = keras_hub.models.DFineBackbone(
        backbone=encoder,
        decoder_in_channels=[128, 128],
        encoder_hidden_dim=128,
        num_denoising=0,
        num_labels=classes,
        hidden_dim=128,
        learn_initial_query=False,
        num_queries=10,
        anchor_image_size=(128, 128),
        feat_strides=[16, 32],
        num_feature_levels=2,
        encoder_in_channels=[512, 1024],
        encode_proj_layers=[1],
        num_attention_heads=8,
        encoder_ffn_dim=512,
        num_encoder_layers=1,
        hidden_expansion=0.34,
        depth_multiplier=0.5,
        eval_idx=-1,
        num_decoder_layers=3,
        decoder_attention_heads=8,
        decoder_ffn_dim=512,
        decoder_n_points=[6, 6],
        lqe_hidden_dim=64,
        num_lqe_layers=2,
        out_features=["stage3", "stage4"],
        image_shape=(128, 128, 3),
    )
    converter = keras_hub.layers.DFineImageConverter(
        image_size=(128, 128),
        scale=1.0 / 255,
        crop_to_aspect_ratio=False,
        bounding_box_format="xyxy",
    )
    processor = keras_hub.models.DFineObjectDetectorPreprocessor(
        image_converter=converter
    )
    model = keras_hub.models.DFineObjectDetector(
        backbone,
        num_classes=classes,
        bounding_box_format="xyxy",
        preprocessor=processor,
    )
    return (model, processor)


def batch(frames, converter):
    """Encode native loss targets: normalized center_xywh, padding labels -1."""
    count = max((len(frame) for frame in frames))
    boxes = np.zeros((len(frames), count, 4), dtype=np.float32)
    labels = np.full((len(frames), count), -1, dtype=np.int32)
    images = []
    for index, frame in enumerate(frames):
        pixels = np.asarray(frame.image, dtype=np.float32)[None]
        images.append(ops.convert_to_numpy(converter(pixels))[0])
        if len(frame):
            coordinates = keras.utils.bounding_boxes.convert_format(
                np.asarray(frame.boxes, dtype=np.float32),
                source="xyxy",
                target="center_xywh",
            )
            width, height = frame.image_size
            boxes[index, : len(frame)] = ops.convert_to_numpy(coordinates) / [
                width,
                height,
                width,
                height,
            ]
            labels[index, : len(frame)] = frame.class_ids
    return (np.stack(images), {"boxes": boxes, "labels": labels})


source = files.resolve("artifacts/datasets/detection")
run = files.resolve("artifacts/runs/dfine")
resume = False
files.mkdir(run)
names = files.load(source / "data.yaml", verbose=False)["names"]
if isinstance(names, list):
    names = dict(enumerate(names))
names = {int(cid): name for cid, name in names.items()}
if set(names) != set(range(len(names))):
    raise ValueError("D-FINE recipe requires contiguous zero-based class IDs")
state = {"epoch": 0, "best": None}
keras.utils.set_random_seed(42)
device = "cpu"
if resume:
    state = files.load(run / "training_state.json", verbose=False)
    model = keras.saving.load_model(run / "last.keras", compile=False)
    processor = model.preprocessor
else:
    model, processor = make_model(len(names))
model.compile(optimizer=keras.optimizers.Adam(0.0001), jit_compile=False)
if resume:
    model.optimizer.build(model.trainable_variables)
    model.load_weights(run / "last.keras")
model.to(device)
model.preprocessor = None
train_frames = datasets.load(
    source, images_dir="images/train", labels_dir="labels/train", verbose=False
)
val_frames = datasets.load(
    source, images_dir="images/val", labels_dir="labels/val", verbose=False
)
train_data = batch(train_frames, processor.image_converter)
val_data = batch(val_frames, processor.image_converter)
files.save(
    run / "klygo-checkpoint.json", {"names": names}, overwrite=True, verbose=False
)


class SaveNative(keras.callbacks.Callback):

    def on_epoch_end(self, epoch, logs=None):
        score = float(logs["val_loss"])
        if not np.isfinite(score):
            raise FloatingPointError("D-FINE validation loss is not finite")
        improved = state["best"] is None or score < state["best"]
        self.model.preprocessor = processor
        try:
            self.model.save(run / "last.keras")
            if improved:
                self.model.save(run / "best.keras")
        finally:
            self.model.preprocessor = None
        state["epoch"] = epoch + 1
        if improved:
            state["best"] = score
        files.save(run / "training_state.json", state, overwrite=True, verbose=False)


try:
    model.fit(
        *train_data,
        validation_data=val_data,
        epochs=30,
        initial_epoch=state["epoch"],
        batch_size=2,
        callbacks=[
            SaveNative(),
            keras.callbacks.CSVLogger(str(run / "history.csv"), append=resume),
            keras.callbacks.TensorBoard(log_dir=str(run / "logs")),
        ]
    )
finally:
    model.preprocessor = processor
```

### Keras with TensorFlow

```python
import os

os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import keras_hub
import tensorflow_text
import numpy as np
from keras import ops
from klygo import datasets, files


def make_model(classes):
    """Build a small native detector without downloading pretrained weights."""
    encoder = keras_hub.models.HGNetV2Backbone(
        stem_channels=[3, 16, 16],
        stackwise_stage_filters=[
            [16, 16, 64, 1, 3, 3],
            [64, 32, 256, 1, 3, 3],
            [256, 64, 512, 2, 3, 5],
            [512, 128, 1024, 1, 3, 5],
        ],
        apply_downsample=[False, True, True, True],
        use_lightweight_conv_block=[False, False, True, True],
        depths=[1, 1, 2, 1],
        hidden_sizes=[64, 256, 512, 1024],
        embedding_size=16,
        use_learnable_affine_block=True,
        hidden_act="relu",
        image_shape=(128, 128, 3),
        out_features=["stage3", "stage4"],
    )
    backbone = keras_hub.models.DFineBackbone(
        backbone=encoder,
        decoder_in_channels=[128, 128],
        encoder_hidden_dim=128,
        num_denoising=0,
        num_labels=classes,
        hidden_dim=128,
        learn_initial_query=False,
        num_queries=10,
        anchor_image_size=(128, 128),
        feat_strides=[16, 32],
        num_feature_levels=2,
        encoder_in_channels=[512, 1024],
        encode_proj_layers=[1],
        num_attention_heads=8,
        encoder_ffn_dim=512,
        num_encoder_layers=1,
        hidden_expansion=0.34,
        depth_multiplier=0.5,
        eval_idx=-1,
        num_decoder_layers=3,
        decoder_attention_heads=8,
        decoder_ffn_dim=512,
        decoder_n_points=[6, 6],
        lqe_hidden_dim=64,
        num_lqe_layers=2,
        out_features=["stage3", "stage4"],
        image_shape=(128, 128, 3),
    )
    converter = keras_hub.layers.DFineImageConverter(
        image_size=(128, 128),
        scale=1.0 / 255,
        crop_to_aspect_ratio=False,
        bounding_box_format="xyxy",
    )
    processor = keras_hub.models.DFineObjectDetectorPreprocessor(
        image_converter=converter
    )
    model = keras_hub.models.DFineObjectDetector(
        backbone,
        num_classes=classes,
        bounding_box_format="xyxy",
        preprocessor=processor,
    )
    return (model, processor)


def batch(frames, converter):
    """Encode native loss targets: normalized center_xywh, padding labels -1."""
    count = max((len(frame) for frame in frames))
    boxes = np.zeros((len(frames), count, 4), dtype=np.float32)
    labels = np.full((len(frames), count), -1, dtype=np.int32)
    images = []
    for index, frame in enumerate(frames):
        pixels = np.asarray(frame.image, dtype=np.float32)[None]
        images.append(ops.convert_to_numpy(converter(pixels))[0])
        if len(frame):
            coordinates = keras.utils.bounding_boxes.convert_format(
                np.asarray(frame.boxes, dtype=np.float32),
                source="xyxy",
                target="center_xywh",
            )
            width, height = frame.image_size
            boxes[index, : len(frame)] = ops.convert_to_numpy(coordinates) / [
                width,
                height,
                width,
                height,
            ]
            labels[index, : len(frame)] = frame.class_ids
    return (np.stack(images), {"boxes": boxes, "labels": labels})


source = files.resolve("artifacts/datasets/detection")
run = files.resolve("artifacts/runs/dfine")
resume = False
files.mkdir(run)
names = files.load(source / "data.yaml", verbose=False)["names"]
if isinstance(names, list):
    names = dict(enumerate(names))
names = {int(cid): name for cid, name in names.items()}
if set(names) != set(range(len(names))):
    raise ValueError("D-FINE recipe requires contiguous zero-based class IDs")
state = {"epoch": 0, "best": None}
keras.utils.set_random_seed(42)
device = "/CPU:0"
with keras.device(device):
    if resume:
        state = files.load(run / "training_state.json", verbose=False)
        model = keras.saving.load_model(run / "last.keras", compile=False)
        processor = model.preprocessor
    else:
        model, processor = make_model(len(names))
    model.compile(optimizer=keras.optimizers.Adam(0.0001), jit_compile=False)
    if resume:
        model.optimizer.build(model.trainable_variables)
        model.load_weights(run / "last.keras")
    model.preprocessor = None
    train_frames = datasets.load(
        source, images_dir="images/train", labels_dir="labels/train", verbose=False
    )
    val_frames = datasets.load(
        source, images_dir="images/val", labels_dir="labels/val", verbose=False
    )
    train_data = batch(train_frames, processor.image_converter)
    val_data = batch(val_frames, processor.image_converter)
    files.save(
        run / "klygo-checkpoint.json", {"names": names}, overwrite=True, verbose=False
    )

    class SaveNative(keras.callbacks.Callback):

        def on_epoch_end(self, epoch, logs=None):
            score = float(logs["val_loss"])
            if not np.isfinite(score):
                raise FloatingPointError("D-FINE validation loss is not finite")
            improved = state["best"] is None or score < state["best"]
            self.model.preprocessor = processor
            try:
                self.model.save(run / "last.keras")
                if improved:
                    self.model.save(run / "best.keras")
            finally:
                self.model.preprocessor = None
            state["epoch"] = epoch + 1
            if improved:
                state["best"] = score
            files.save(
                run / "training_state.json", state, overwrite=True, verbose=False
            )

    try:
        model.fit(
            *train_data,
            validation_data=val_data,
            epochs=30,
            initial_epoch=state["epoch"],
            batch_size=2,
            callbacks=[
                SaveNative(),
                keras.callbacks.CSVLogger(str(run / "history.csv"), append=resume),
                keras.callbacks.TensorBoard(log_dir=str(run / "logs")),
            ]
        )
    finally:
        model.preprocessor = processor
```

Set `resume=True` in a fresh process with the same graph, optimizer, dataset and
class ordering. The callback restores preprocessing before full saves; targets
are converted exactly once for fit. Selection here uses validation **loss**, not
AP; report parsing must use `best="loss", mode="min"` as below. Do not compare its
best file directly with AP-selected recipes as though selection were identical.

## Resume

The native compile/fit workflow above owns training. Set resume=True with the
same full model, optimizer, dataset and class ordering. The separately recorded
background probe is diagnostic evidence, not a training entry point or an
installed D-FINE/KerasHub CLI. JAX/XLA/static denoising settings remain outside
acceptance. Keep the reviewed dependency patch in each environment.

## Weight directory and Klygo reload

```text
artifacts/runs/dfine/
  best.keras
  last.keras
  training_state.json
  klygo-checkpoint.json
  history.csv
  logs/events.out.tfevents.*
```

```python
from klygo import models, reports

run = "artifacts/runs/dfine"
detector = models.load("keras-hub/dfine-nano-coco", weights=run, device="cuda:0")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="keras", best="loss", mode="min")
print(detector.names, report["best_metrics"])
```

For the diagnostic-only run read `background_diagnostic.json` directly; reports
cannot manufacture loss history when no CSV/events were written. The full model
retains the smaller architecture actually trained rather than replacing it with
the registry preset on reload.
