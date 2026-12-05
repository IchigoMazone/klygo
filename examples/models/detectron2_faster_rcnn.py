"""Run the pretrained detectron2/faster-rcnn-r50-fpn model through Klygo."""

import argparse
import sys

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32", "float64"), default=None)
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    detector = models.load("detectron2/faster-rcnn-r50-fpn", device=args.device, dtype=args.dtype)
    results = detector.predict(args.source, threshold=args.threshold, verbose=False)
    print(detector.model_id, len(results), results.total_objects)


if __name__ == "__main__":
    main()
