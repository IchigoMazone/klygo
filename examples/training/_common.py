"""Dataset and reference COCO evaluation shared only by runnable training examples."""

import hashlib
import numpy as np
from klygo import datasets, files, postprocessing as post


def load_split(root, split):
    return datasets.load(
        root, images_dir=f"images/{split}", labels_dir=f"labels/{split}", verbose=False
    )


def fingerprint(root):
    root = files.path(root)
    digest = hashlib.sha256()
    for path in sorted(files.find(root, "*", recursive=True)):
        if not files.is_file(path) or files.extension(path) == ".cache":
            continue
        digest.update(files.as_posix(files.relative(path, root)).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def reference_evaluate(detector, truth, names, *, confidence=0.001, iou=0.5, limit=100):
    """Evaluate bbox-only, non-crowd targets with the reference COCO API."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    predictions = truth.copy()
    predictions.repredict(detector, threshold=confidence, verbose=False)
    post.compose(
        [post.threshold(confidence), post.nms(iou), post.clip(), post.top(limit)]
    )(predictions)
    lookup = {name: index + 1 for index, name in enumerate(names.values())}
    images, annotations, detections = [], [], []
    for index, (target, prediction) in enumerate(
        zip(truth, predictions, strict=True), 1
    ):
        width, height = target.image_size
        images.append({"id": index, "width": width, "height": height})
        for frame, destination in ((target, annotations), (prediction, detections)):
            for j, (box, label) in enumerate(zip(frame.boxes, frame.labels)):
                x1, y1, x2, y2 = map(float, box)
                record = {
                    "id": len(destination) + 1,
                    "image_id": index,
                    "category_id": lookup[label],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
                if destination is detections:
                    record["score"] = float(frame.scores[j])
                destination.append(record)
    categories = [{"id": cid, "name": name} for name, cid in lookup.items()]
    ground = COCO()
    ground.dataset = {
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    ground.createIndex()
    detected = COCO()
    detected.dataset = {
        "images": images,
        "annotations": detections,
        "categories": categories,
    }
    detected.createIndex()
    evaluator = COCOeval(ground, detected, "bbox")
    evaluator.params.maxDets = [1, 10, limit]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "mAP50-95": float(evaluator.stats[0]) if evaluator.stats[0] >= 0 else None,
        "mAP50": float(evaluator.stats[1]) if evaluator.stats[1] >= 0 else None,
    }, predictions
