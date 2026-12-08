# Torchvision native execution

Faster R-CNN and custom wrappers own tensor preparation, model calls and result conversion.

The former `klygo.models.backend.torchvision` import has been removed. Use a registered
model through `models.load`, or define a `models.Detector` subclass that owns
its native framework calls. Return standardized frames using
`outputs.build_detections(images, formatted, names=self.names)`.

Use the existing hooks for conversion and native model APIs for placement.
[Benchmark runtime inspection](common.md) selects native synchronization without
exposing a models.runtime namespace.

See [execution responsibilities and prediction sessions](../README.md),
[Detector](../../api/Detector.md), and the
[four-framework smoke workflow](../../../integration/native-execution-smoke.md).

The registered Faster R-CNN configures `processor = Compose([ToTensor()])` in its wrapper and
passes it to `TorchvisionTransform(processor=...)`. A compatible native Compose
can replace that single transform. The wrapper then calls `TorchvisionInput`
with the prepared tensors to select the model's current device and dtype.
Resize and normalization remain inside Torchvision's model-owned transform.

## Custom Torch checkpoint

```python
import torch
from klygo import models

torch.save({"state_dict": model.state_dict(), "names": names}, "best.pth")
detector = models.load(
    "torchvision/faster-rcnn-mobilenet-v3-large-fpn", weights="best.pth",
)
```

The loader uses `torch.load(..., map_location="cpu", weights_only=True)`, restores
the state_dict and reads class names from the checkpoint. Names may be an integer
ID mapping or an ordered list; native IDs are preserved. The checkpoint must
match the selected architecture. Bare state_dict files require explicit `model_class_names` or a JSON
`<weights>.json` sidecar containing `names`; unknown custom classes never fall
back to COCO/VOC names. Tiny YOLOv2 checkpoints may include `model_config`
with anchors/num_classes. Native errors report incompatible architectures.
Faster R-CNN infers head size from the saved classifier, including background
slot 0. Foreground labels start at 1; include background at index 0 when
using a names list, or supply a mapping such as `{1: "cat", 2: "dog"}`.
