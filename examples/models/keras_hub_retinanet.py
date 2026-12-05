"""Run the pretrained keras-hub/retinanet-resnet50-fpn-coco model through Klygo."""

import argparse
import sys

import os

os.environ["KERAS_BACKEND"] = "torch"

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    detector = models.load("keras-hub/retinanet-resnet50-fpn-coco")
    results = detector.predict(args.source, threshold=args.threshold, verbose=False)
    print(detector.model_id, len(results), results.total_objects)


if __name__ == "__main__":
    main()
