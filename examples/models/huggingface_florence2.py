"""Run Florence-2 through the public Klygo detector API."""

import argparse
import sys

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--device")
    placement.add_argument("--device-map")
    parser.add_argument("--dtype", default=None)
    args = parser.parse_args()
    detector = models.load(
        "huggingface/florence-2-base",
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
    )
    result = detector.predict(args.source, verbose=False)
    print(detector.model_id, len(result), result.total_objects)


if __name__ == "__main__":
    main()
