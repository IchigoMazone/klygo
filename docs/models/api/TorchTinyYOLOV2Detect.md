# `TorchTinyYOLOV2Detect`

Builds the canonical nine-convolution Tiny YOLOv2 VOC architecture directly
from `torch.nn`. No Torchvision, KerasHub or KerasCV architecture is used.
Default weights are random; supply a compatible trained checkpoint for useful
predictions. Original Darknet binary `.weights` files are not accepted.

```python
from klygo import models

detector = models.load("torch/tiny-yolov2-voc", weights="trained.pt")
results = detector.predict("image.jpg", verbose=False)
```

## Contract

Native output is the model's own `(B, N, 4 + C)` dense tensor: normalized xyxy
coordinates followed by C class confidences (20 for the default VOC model). The region head is part of the
native architecture and remains differentiable. Both frameworks use this same
output layout. `DenseDetectionOutput()` only performs source-size scaling and builds detection
frames. Score/class filtering, NMS, clipping and output limiting require explicit
operations on the returned detections.
Input image_size must be a positive multiple of 32. When omitted, the loader
uses checkpoint preprocessing.image_size, then falls back to 416. An explicit
image_size overrides the checkpoint setting.

## Setup and verification

Install `klygo[torch]`, which includes Torchvision for the externally configured
`transforms.v2.Compose` preprocessing pipeline. The architecture still uses only
`torch.nn` layers.
Optional dependency errors raise ImportError; invalid sizes, anchors or tasks
raise ValueError. Checkpoint and native framework errors propagate.

- [Runnable example](../../../examples/models/torch_tiny_yolov2.py)
- [Native architecture and VLM guide](../execution/native-architectures.md)
- [Regression tests](../../../test/models/test_native_architectures.py)

## Custom Torch checkpoint

```python
import torch
from klygo import models

torch.save({"state_dict": model.state_dict(), "names": names}, "best.pth")
detector = models.load(
    "torch/tiny-yolov2-voc", weights="best.pth",
)
```

The loader uses `torch.load(..., map_location="cpu", weights_only=True)`, restores
the state_dict and reads class names from the checkpoint. Names may be an integer
ID mapping or an ordered list; native IDs are preserved. The checkpoint must
match the selected architecture. Bare state_dict files require explicit `model_class_names` or a JSON
`<weights>.json` sidecar containing `names`; unknown custom classes never fall
back to COCO/VOC names. Tiny YOLOv2 checkpoints may include `model_config`
with anchors/num_classes. Native errors report incompatible architectures.
Tiny YOLOv2 sizes its head using the highest class ID plus one. Ordinary
custom labels use contiguous IDs starting at 0.
