"""Run real pretrained detection through all four framework families.

This is a correctness smoke run, not a labeled accuracy or GPU FPS benchmark.
Run from the repository root with PYTHONPATH=. Runtime files stay in artifacts/.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import subprocess
import sys
import time

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
from PIL import Image

from klygo import files, media, models, graphics


def snapshot(result):
    """Check and retain outputs for reproducible managed/stream comparisons."""
    frames = []
    for frame in result:
        boxes = np.asarray(frame.boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(frame.scores, dtype=np.float64)
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise AssertionError("Non-finite detection output")
        frames.append(
            {
                "boxes": boxes.tolist(),
                "scores": scores.tolist(),
                "labels": list(frame.labels),
            }
        )
    return frames


def run_one(backend, source, root):
    import torch

    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if backend == "ultralytics":
        weights = files.join(root, "cache", "yolov8n.pt")
        if not files.is_file(weights):
            files.download(
                "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
                files.parent(weights),
                verbose=False,
            )
        detector = models.load(
            "ultralytics/yolov8n", model_weights=str(weights), device=device, imgsz=320
        )
    elif backend == "huggingface":
        detector = models.load("huggingface/detr-resnet-50", device=device)
    elif backend == "torchvision":
        detector = models.load(
            "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn", device=device
        )
    else:
        detector = models.load("keras-hub/dfine-nano-coco", device=device)

    positive = media.to_pil(media.load(source, verbose=False)[0])
    negative = Image.new("RGB", positive.size, "black")
    images = [positive, negative]
    started = time.perf_counter()
    result = detector.predict(images, workers=0, verbose=False)
    managed = snapshot(result)
    if len(managed) != 2 or not managed[0]["boxes"]:
        raise AssertionError("Expected two frames and detections on the positive image")
    streamed = snapshot(detector.predict(images, stream=True, workers=0, verbose=False))
    for left, right in zip(managed, streamed):
        if left["labels"] != right["labels"]:
            raise AssertionError("Managed and stream labels differ")
        np.testing.assert_allclose(left["boxes"], right["boxes"], atol=0.01, rtol=0)
        np.testing.assert_allclose(left["scores"], right["scores"], atol=1e-5, rtol=0)
    native_output = detector.predict(positive, native=True, verbose=False)
    if native_output is None:
        raise AssertionError("Native inference returned no payload")
    native = {"type": type(native_output).__name__, "returned": True}
    early = detector.predict(images, stream=True, workers=0, verbose=False)
    next(iter(early))
    early.close()
    if "klygo.models.backend" in sys.modules:
        raise AssertionError("Removed backend package was imported")

    preview = graphics.draw_bboxes(positive, result[0])
    media.save(
        files.join(root, f"{backend}.jpg"), preview, overwrite=True, verbose=False
    )
    report = {
        "backend": backend,
        "model": detector.model_id,
        "device": device,
        "source_sha256": files.hash(source),
        "managed": managed,
        "stream": streamed,
        "native": native,
        "early_close": True,
        "seconds_all_checks": time.perf_counter() - started,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "torchvision",
                "transformers",
                "ultralytics",
                "keras",
                "keras-hub",
            )
        },
    }
    files.save(
        files.join(root, f"{backend}.json"), report, overwrite=True, verbose=False
    )
    print(
        f"PASS {backend}: device={device}, detections={[len(x['boxes']) for x in managed]}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["all", "ultralytics", "huggingface", "torchvision", "keras"],
        default="all",
    )
    parser.add_argument("--source", default=None)
    parser.add_argument("--artifacts", default="artifacts/integration/native-execution")
    args = parser.parse_args()
    files.mkdir(args.artifacts)
    source = args.source or str(
        files.download(
            "https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg",
            args.artifacts,
            overwrite=True,
            verbose=False,
        )
    )
    if args.backend != "all":
        run_one(args.backend, source, args.artifacts)
        return
    statuses = {}
    for backend in ("ultralytics", "huggingface", "torchvision", "keras"):
        completed = subprocess.run(
            [
                sys.executable,
                __file__,
                "--backend",
                backend,
                "--source",
                source,
                "--artifacts",
                args.artifacts,
            ],
            check=False,
        )
        statuses[backend] = completed.returncode
    files.save(
        files.join(args.artifacts, "status.json"),
        statuses,
        overwrite=True,
        verbose=False,
    )
    if any(statuses.values()):
        raise SystemExit(f"Backend failures: {statuses}")


if __name__ == "__main__":
    main()
