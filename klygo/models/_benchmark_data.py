"""Shared labeled inputs for representative model benchmarks."""

from collections.abc import Mapping
import tempfile

from klygo import archive, datasets, files, media
from . import utils
from ._cache import cache_lock
from .detection.results import Detection, Detections
from .detection._labels import COCO
from ._benchmark import _plain, _digest

_COCO_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
_COCO_CACHE = "artifacts/datasets/coco128"


def _coco128():
    root = files.path(_COCO_CACHE).resolve()
    images = root / "images" / "train2017"
    labels = root / "labels" / "train2017"
    with cache_lock(root):
        if not files.is_dir(images) or not files.is_dir(labels):
            files.mkdir(files.parent(root))
            with tempfile.TemporaryDirectory(
                prefix="coco128-", dir=files.parent(root)
            ) as temporary:
                files.download(_COCO_URL, temporary, verbose=False)
                archive.extract(
                    files.path(temporary) / "coco128.zip", temporary, verbose=False
                )
                staged = files.path(temporary) / "coco128"
                if not files.is_dir(
                    staged / "images" / "train2017"
                ) or not files.is_dir(staged / "labels" / "train2017"):
                    raise ValueError(
                        "COCO128 archive does not contain its image/label directories"
                    )
                # Publish one shared dataset; never copy inputs into model run folders.
                files.move(staged, root, overwrite=False)
        yaml = root / "benchmark_coco128.yaml"
        if not files.is_file(yaml):
            files.save(yaml, {"names": list(COCO)}, verbose=False)
    loaded = datasets.load(
        root,
        images_dir="images/train2017",
        labels_dir="labels/train2017",
        yaml_name="benchmark_coco128.yaml",
        verbose=False,
    )
    if len(loaded) != 128:
        raise ValueError("Cached COCO128 must contain exactly 128 images")
    return loaded


def _labeled(value, images=None):
    if isinstance(value, Mapping) and "_benchmark_targets" in value:
        from .detection.results import build_detections

        if images is None or len(images) != len(value["_benchmark_targets"]):
            raise ValueError("Encoded targets must match the image count")
        return Detections(
            build_detections(
                images, value["_benchmark_targets"], names=value.get("names")
            )
        )
    if isinstance(value, Detections):
        if value.is_stream:
            raise ValueError(
                "Representative targets must be materialized, not streaming"
            )
        return value
    if isinstance(value, Detection):
        return Detections([value])
    if isinstance(value, (str,)) or hasattr(value, "__fspath__"):
        return datasets.load(value, verbose=False)
    raise TypeError(
        "target must be Detections or a flat labeled YOLO dataset directory"
    )


def _resolve_data(source, target=None):
    """Use COCO128 by default, or preserve the caller's labeled dataset size."""
    if source is None:
        truth = _coco128()
        images = [media.to_pil(frame.image).convert("RGB") for frame in truth]
        if target is not None:
            truth = _labeled(target, images)
        origin = "coco128"
    elif isinstance(source, Mapping) and source.get("_benchmark_dataset") == "coco128":
        root = files.path(source["root"])
        truth = datasets.load(
            root,
            images_dir="images/train2017",
            labels_dir="labels/train2017",
            yaml_name="benchmark_coco128.yaml",
            verbose=False,
        )
        images = [media.to_pil(frame.image).convert("RGB") for frame in truth]
        if target is not None:
            truth = _labeled(target, images)
        origin = "coco128"
    elif isinstance(source, (Detection, Detections)):
        truth = _labeled(source) if target is None else None
        collection = _labeled(source)
        images = [media.to_pil(frame.image).convert("RGB") for frame in collection]
        if target is not None:
            truth = _labeled(target, images)
        origin = "labeled_collection"
    elif target is None:
        truth = _labeled(source)
        images = [media.to_pil(frame.image).convert("RGB") for frame in truth]
        origin = str(source)
    else:
        if hasattr(source, "__next__") or getattr(source, "is_stream", False):
            raise ValueError(
                "Representative benchmarks require a reusable finite image source"
            )
        resolved, _ = utils.resolve_images(source)
        try:
            images = [media.to_pil(image).convert("RGB") for image in resolved]
        finally:
            close = getattr(resolved, "close", None)
            if callable(close):
                close()
        truth = _labeled(target, images)
        origin = "custom_source"
    if not images or len(images) != len(truth):
        raise ValueError(
            "Representative images and targets must have the same nonzero frame count"
        )
    if any(
        tuple(image.size) != tuple(frame.image_size)
        for image, frame in zip(images, truth)
    ):
        raise ValueError("Target image sizes must match source images in input order")
    if not sum(len(frame.boxes) for frame in truth):
        raise ValueError("mAP requires at least one ground-truth object")
    identity = {
        "origin": origin,
        "images": _plain(images),
        "target": _target_identity(truth),
    }
    return (
        images,
        truth,
        {**identity, "sha256": _digest(identity), "image_count": len(images)},
    )


def _target_identity(target):
    return [
        {
            "index": index,
            "image_size": list(frame.image_size),
            "boxes": _plain(frame.boxes),
            "labels": list(frame.labels),
        }
        for index, frame in enumerate(target)
    ]


def _encode_targets(target):
    return {
        "_benchmark_targets": [
            {
                "boxes": _plain(frame.boxes),
                "labels": list(frame.labels),
                "class_ids": list(frame.class_ids),
                "scores": [1.0] * len(frame.boxes),
            }
            for frame in target
        ],
        "names": dict(target.names),
    }


def worker_data(source, target):
    """Validate once in the parent; send plain targets rather than live owner graphs."""
    images, truth, identity = _resolve_data(source, target)
    if source is None:
        source = {
            "_benchmark_dataset": "coco128",
            "root": str(files.path(_COCO_CACHE).resolve()),
        }
        target = _encode_targets(truth) if target is not None else None
    elif isinstance(source, (Detection, Detections)):
        source, target = images, _encode_targets(truth)
    elif isinstance(target, (Detection, Detections)):
        target = _encode_targets(truth)
    return source, target, identity
