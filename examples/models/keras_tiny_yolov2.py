"""Run Keras through the public Klygo detector API."""

import argparse
import sys
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    parser.add_argument(
        "--weights", required=True, help="Compatible trained checkpoint"
    )
    args = parser.parse_args()
    detector = models.load("keras-tiny-yolov2-voc", weights=args.weights)
    result = detector.predict(args.source, verbose=False)
    print(detector.model_id, len(result), result.total_objects)


if __name__ == "__main__":
    main()
