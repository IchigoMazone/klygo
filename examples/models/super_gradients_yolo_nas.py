"""Run SuperGradients YOLO-NAS through Klygo's native prediction contract."""

import argparse
import sys

# Keep adjacent example modules from shadowing package imports.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image, video, or image directory")
    parser.add_argument(
        "--model",
        choices=[
            "super-gradients/yolo-nas-s",
            "super-gradients/yolo-nas-m",
            "super-gradients/yolo-nas-l",
        ],
        default="super-gradients/yolo-nas-s",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights", help="Optional compatible local checkpoint")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument(
        "--native", action="store_true", help="Return the upstream prediction object"
    )
    args = parser.parse_args()

    options = {"device": args.device}
    if args.weights:
        options["weights"] = args.weights
    detector = models.load(args.model, **options)
    result = detector.predict(
        args.source, threshold=args.threshold, native=args.native, verbose=False
    )
    if args.native:
        print(detector.model_id, type(result).__name__)
    else:
        print(detector.model_id, len(result), result.total_objects)


if __name__ == "__main__":
    main()
