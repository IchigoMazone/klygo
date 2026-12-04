"""Run both benchmark APIs offline with a deterministic detector."""

import sys

sys.path.pop(0)

import tempfile
from klygo import files, models
from klygo.models.detection import results as outputs


class DemoDetector(models.Detector):
    """Exercise benchmark contracts without downloading a checkpoint."""

    def __init__(self, name="demo"):
        super().__init__(metadata={
            "model_id": name, "flags": {"model": False, "post": True},
            "priority": {"post": ["threshold"]},
            "model": {}, "post": {"threshold": .25},
        }, backend="Custom")

    def forward(self, images, prompt=None, native=False, **kwargs):
        records = [{"boxes": [], "scores": [], "labels": [], "class_ids": []}
                   for _ in images]
        return records if native else outputs.build_detections(images, records)


def main():
    detector = DemoDetector()
    latency = detector.benchmark(iterations=2, warmup=0)
    print("Prepared-input images/second:", latency["fps"])
    with tempfile.TemporaryDirectory() as workspace:
        root = files.path(workspace)
        single = detector.benchmark(preset="compatibility", save=root / "single", verbose=False)
        print("Single-model cases:", single["counts"])
        suite = models.benchmark(
            [detector, DemoDetector("second")], preset="compatibility",
            modules=["modes", "outputs", "cleanup"], save=root / "suite", verbose=False,
        )
        print("Multi-model outcomes:", suite["counts"])
        resumed = models.benchmark(
            [detector, DemoDetector("second")], preset="compatibility",
            modules=["modes", "outputs", "cleanup"], save=root / "suite",
            resume=True, verbose=False,
        )
        print("Resumed coverage:", resumed["coverage"])


if __name__ == "__main__":
    main()
