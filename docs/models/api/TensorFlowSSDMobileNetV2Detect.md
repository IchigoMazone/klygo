# `TensorFlowSSDMobileNetV2Detect`

```python
from klygo import models

detector = models.load("tensorflow/ssd-mobilenet-v2-320-coco")
results = detector.predict("image.jpg", threshold=0.4)
```

Registered names: `tensorflow/ssd-mobilenet-v2-320-coco`, `tensorflow/ssd-mobilenet-v2-fpnlite-320-coco`, `tensorflow/ssd-mobilenet-v2-fpnlite-640-coco`, `tensorflow/ssd-mobilenet-v1-fpn-640-coco`.

This Detector subclass builds the concrete architecture described in the
[backend guide](../execution/additional-backends.md). Its registered defaults
load official pretrained weights and require TensorFlow. `transform_hook` is a
`TFDetectionTransform`. For fixed signature height/width, the wrapper builds
`tf.keras.Sequential` with `Resizing` directly in its constructor. Dynamic
signatures keep graph-owned resize. Pixel values remain in [0, 255] because
the SavedModel expects uint8 RGB and owns normalization.

## Contract

`TensorFlowSSDMobileNetV2Detect(metadata, **kwargs)` accepts the resolved model schema. Config and
checkpoint overrides must match the chosen architecture. `forward(images,
prompt=None, native=False, **kwargs)` returns original model forward output
in native mode and managed Detection frames otherwise. `predict()` owns media
loading, batching, streaming and result collection. Class-name prompts are validated against the class map; conversion does not
filter detections. Use Detections.keep explicitly to select labels. Native mode preserves the backend's original
payload and its object identity.

## Errors

Optional dependency failures raise ImportError. Unsupported device overrides,
class layouts, pipeline configurations or input shapes raise ValueError.
Framework loading and inference exceptions propagate.

## Example and tests

- [Runnable example](../../../examples/models/tensorflow_ssd_mobilenet_v2.py)
- [Regression tests](../../../test/models/test_additional_backends.py)
- [Setup and complete usage](../execution/additional-backends.md)
