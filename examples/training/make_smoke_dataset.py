"""Create a deterministic, partitioned two-class fixture for training smoke tests.

Synthetic smoke data checks the workflow; it is not an accuracy benchmark.
"""

from PIL import Image, ImageDraw
from klygo import files, media


def make_dataset(root):
    root = files.path(root)
    for split, count, offset in (("train", 4, 0), ("val", 2, 30), ("test", 2, 60)):
        files.mkdir(root / "images" / split)
        files.mkdir(root / "labels" / split)
        for index in range(count):
            image = Image.new("RGB", (64, 64), (offset + index * 3, 20, 30))
            label = ""
            if index % 3 != 2:
                cid = index % 2
                ImageDraw.Draw(image).rectangle(
                    (8, 8, 31, 31), fill=(220, 30, 30) if cid == 0 else (30, 220, 30)
                )
                label = f"{cid} 0.3125 0.3125 0.375 0.375"
            media.save(
                root / "images" / split / f"sample_{index}.png", image, verbose=False
            )
            files.save(
                root / "labels" / split / f"sample_{index}.txt", label, verbose=False
            )
    files.save(
        root / "data.yaml",
        {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {0: "red_object", 1: "green_object"},
        },
        verbose=False,
    )
    return root
