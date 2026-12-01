"""Run Florence-2 through the public Klygo detector API."""

import argparse
import sys

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    args = parser.parse_args()
    detector = models.load("florence-2-base")
    result = detector.predict(args.source, verbose=False)
    print(detector.model_id, len(result), result.total_objects)


if __name__ == "__main__":
    main()
