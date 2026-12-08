"""Native D-FINE background/mixed-batch execution probe, not an accuracy recipe.

Apply patch_keras_hub_dfine in a separate process first. Set KERAS_BACKEND before
starting Python. Uses random weights and the train/test splits of a tiny dataset.
"""

import argparse
from contextlib import nullcontext

import keras
import keras_hub
import numpy as np
from keras import ops

from klygo import files, models
from ._common import load_split, reference_evaluate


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
    return model, processor


def batch(frames, converter):
    """Encode native loss targets: normalized center_xywh, padding labels -1."""
    count = max(len(frame) for frame in frames)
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
    return np.stack(images), {"boxes": boxes, "labels": labels}


def verify(source, output, device=None):
    """Check genuine empty targets, mixed padding, checkpoint resume and inference."""
    output = files.path(output)
    if files.exists(output) and files.list_entries(output):
        raise FileExistsError("Use an empty output directory")
    files.mkdir(output)
    names = files.load(files.path(source) / "data.yaml", verbose=False)["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    files.save(
        output / "klygo-checkpoint.json",
        {"names": names},
        overwrite=True,
        verbose=False,
    )
    frames = load_split(source, "train")
    background = next(frame for frame in frames if not len(frame))
    positive = next(frame for frame in frames if len(frame))
    keras.utils.set_random_seed(42)
    # TensorFlow placement belongs to creation; Torch supports native .to().
    with keras.device(device) if device is not None else nullcontext():
        model, processor = make_model(len(names))
    if keras.backend.backend() == "torch":
        model.to(device)
    model.compile(optimizer=keras.optimizers.Adam(0.0001), jit_compile=False)
    model.preprocessor = None
    histories = {}
    for label, items in [
        ("background_only", [background, background]),
        ("mixed", [positive, background]),
        ("complete", frames),
    ]:
        history = model.fit(
            *batch(items, processor.image_converter),
            epochs=1,
            batch_size=len(items),
            verbose=0,
        ).history
        if not all(np.isfinite(values).all() for values in history.values()):
            raise AssertionError(history)
        histories[label] = history
        print(label, history, flush=True)
    model.preprocessor = processor
    checkpoint = output / "last.keras"
    model.save(checkpoint)
    with keras.device(device) if device is not None else nullcontext():
        fresh = keras.saving.load_model(checkpoint, compile=False)
    fresh.compile(optimizer=keras.optimizers.Adam(0.0001), jit_compile=False)
    fresh.optimizer.build(fresh.trainable_variables)
    fresh.load_weights(checkpoint)
    assert int(ops.convert_to_numpy(fresh.optimizer.iterations)) == 3
    assert all(
        np.array_equal(a, b) for a, b in zip(model.get_weights(), fresh.get_weights())
    )
    if keras.backend.backend() == "torch":
        fresh.to(device)
    fresh.preprocessor = None
    history = fresh.fit(
        *batch(frames, processor.image_converter),
        epochs=1,
        batch_size=len(frames),
        verbose=0,
    ).history
    assert all(np.isfinite(values).all() for values in history.values())
    assert int(ops.convert_to_numpy(fresh.optimizer.iterations)) == 4
    fresh.preprocessor = processor
    fresh.save(checkpoint)
    detector = models.load(
        "keras-hub/dfine-nano-coco",
        weights=checkpoint,
        class_names=names,
        device=device,
    )
    test = load_split(source, "test")
    detector.predict(test[0].image, native=True, verbose=False)
    detector.predict(test[0].image, verbose=False)
    metrics, _ = reference_evaluate(detector, test, names)
    result = {
        "status": "PASS",
        "backend": keras.backend.backend(),
        "optimizer_iterations": 4,
        "background_sample": True,
        "mixed_padded_batch": True,
        "checkpoint_weights_exact": True,
        "native_managed": True,
        "common_evaluation": metrics,
        "losses": histories,
    }
    files.save(
        output / "background_diagnostic.json", result, overwrite=True, verbose=False
    )
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--device")
    args = parser.parse_args()
    verify(args.source, args.output, args.device)
