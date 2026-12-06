# `KerasTinyYOLOV2Detect`

Builds the canonical nine-convolution Tiny YOLOv2 VOC architecture directly
from `keras.layers`. No Torchvision, KerasHub or KerasCV architecture is used.
Default weights are random; supply a compatible trained checkpoint for useful
predictions. Original Darknet binary `.weights` files are not accepted.

```python
import os
os.environ["KERAS_BACKEND"] = "torch"

from klygo import models

detector = models.load("keras/tiny-yolov2-voc", weights="trained.weights.h5")
results = detector.predict("image.jpg", verbose=False)
```

## Contract

Native output is the model's own `(B, N, 24)` dense tensor: normalized xyxy
coordinates followed by 20 class confidences. The region head is part of the
native architecture and remains differentiable. Both frameworks use this same
output layout. `DenseDetectionOutput()` only performs source-size scaling and builds detection
frames. Score/class filtering, NMS, clipping and output limiting require explicit
operations on the returned detections.
Input image_size must be a positive multiple of 32 (default 416).
Set `KERAS_BACKEND=torch` or `KERAS_BACKEND=tensorflow` before imports. The wrapper
uses native Torch `.to(device)` or TensorFlow construction scopes, and configures
dtype in the Keras constructor for its compute policy.

## Setup and verification

Install `klygo[keras]`, which includes Torch.
Optional dependency errors raise ImportError; invalid sizes, anchors or tasks
raise ValueError. Checkpoint and native framework errors propagate.

- [Runnable example](../../../examples/models/keras_tiny_yolov2.py)
- [Native architecture and VLM guide](../execution/native-architectures.md)
- [Regression tests](../../../test/models/test_native_architectures.py)
