"""Demonstrate models.Detector."""

import sys

# Prevent metadata.py and base.py from shadowing Python support modules.
sys.path.pop(0)

from PIL import Image

from klygo import models
from klygo.models.detection import results as outputs


class DemoDetector(models.Detector):
    """Small deterministic example; no external weights are required."""

    def __init__(self):
        super().__init__(
            backend="Custom",
            metadata={
                "model_id": "demo",
                "flags": {"model": False, "post": True},
                "priority": {"post": ["threshold"]},
                "model": {},
                "post": {"threshold": 0.25},
            },
        )

    def forward(self, images, prompt=None, native=False):
        labels = prompt or ["object"]
        names = dict(enumerate(labels))
        predictions = [
            {
                "boxes": [[1, 2, 10, 12]],
                "scores": [0.9],
                "labels": [labels[0]],
                "class_ids": [0],
            }
            for _ in images
        ]
        if native:
            return predictions
        return outputs.build_detections(images, predictions, names=names)


detector = DemoDetector()
image = Image.new("RGB", (24, 24), "white")
first = detector(image, prompt=["person"], threshold=0.5, verbose=False)
second = detector(image, verbose=False)
packed = detector([image, image], packed=True, verbose=False)
stream = detector(
    [image, image, image],
    batch=2,
    workers=1,
    prefetch=1,
    stream=True,
    verbose=False,
)
print("Streaming container:", type(stream).__name__, stream.is_stream)
print("Streamed frame indices:", [frame.frame_index for frame in stream])
print("Remembered configuration:", detector.predict_config)
print("Original result context:", first[0].metadata)
print("Second result context:", second[0].metadata)
print("Packed output:", packed.is_packed, packed.total_objects)
print("Requested runtime configuration:", detector.metadata["model"])
report = detector.benchmark(
    image,
    threshold=0.8,
    iterations=2,
    warmup=1,
)
print("Benchmark configuration:", report["predict_config"])
print("Configuration after benchmark:", detector.predict_config)
config_path = detector.export("artifacts/models/demo-config.json", overwrite=True)
print("Exported configuration:", config_path)

raw = detector.predict([image], raw=True, verbose=False)
native = detector.predict([image, image], native=True, batch=2, verbose=False)
assert isinstance(raw, list) and isinstance(native, list)
