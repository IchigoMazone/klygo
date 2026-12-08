"""Demonstrate models.load."""

import sys

# Prevent metadata.py and base.py from shadowing Python support modules.
sys.path.pop(0)

from klygo import models
model = models.Detector()
print(models.load(model) is model)
# Optional native example: python examples/models/load.py --native-run
if "--native-run" in sys.argv:
    # A run directory can carry weights and the metadata needed by the native loader.
    from tempfile import TemporaryDirectory
    import torch
    from klygo import files

    with TemporaryDirectory() as temporary:
        run = files.path(temporary)
        files.mkdir(run / "weights")
        original = models.load("torch/tiny-yolov2-voc", device="cpu", image_size=32)
        torch.save({
            "state_dict": original.model.state_dict(),
            "names": original.names,
            "preprocessing": {"image_size": 32},
        }, run / "weights/best.pth")
        restored = models.load("torch/tiny-yolov2-voc", weights=run, device="cpu")
        assert restored.names == original.names
        print(restored.metadata["model"]["weights"])
