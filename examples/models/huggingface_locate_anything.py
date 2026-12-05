"""Run the pinned NVIDIA Locate Anything model with explicit remote-code consent."""

import argparse
import sys

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    parser.add_argument("prompt", nargs="+", help="Object labels to locate")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--device")
    placement.add_argument("--device-map")
    parser.add_argument("--dtype", default=None)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    detector = models.load(
        "huggingface/locate-anything-3b",
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
        weights=args.weights,
        model_trust_remote_code=args.trust_remote_code,
    )
    results = detector.predict(args.source, prompt=args.prompt, verbose=False)
    print(detector.model_id, len(results), results.total_objects)


if __name__ == "__main__":
    main()
