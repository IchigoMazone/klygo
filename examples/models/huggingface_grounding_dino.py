"""Run Grounding DINO with explicit prompts and native loader options."""

import argparse
import sys

# Prevent adjacent metadata.py from shadowing Python modules.
sys.path.pop(0)

from klygo import models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Input image or video")
    parser.add_argument("prompt", nargs="+", help="Object labels to detect")
    parser.add_argument("--model", choices=("huggingface/grounding-dino-tiny", "huggingface/grounding-dino-base"), default="huggingface/grounding-dino-tiny")
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--device")
    placement.add_argument("--device-map")
    parser.add_argument("--dtype", default=None)
    args = parser.parse_args()
    detector = models.load(
        args.model,
        device=args.device,
        dtype=args.dtype,
        device_map=args.device_map,
    )
    results = detector.predict(args.source, prompt=args.prompt, verbose=False)
    print(detector.model_id, len(results), results.total_objects)


if __name__ == "__main__":
    main()
