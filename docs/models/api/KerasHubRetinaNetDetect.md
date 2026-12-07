# `KerasHubRetinaNetDetect`

```python
from klygo import models

detector = models.load("keras-hub/retinanet-resnet50-fpn-coco")
results = detector.predict("image.jpg", threshold=0.4)
```

Registered names: `keras-hub/retinanet-resnet50-fpn-coco`, `keras-hub/retinanet-resnet50-fpn-v2-coco`.

This Detector subclass builds the concrete architecture described in the
[backend guide](../execution/additional-backends.md). Its registered defaults
load official pretrained weights. Built-in Keras models support `KERAS_BACKEND=torch` and `KERAS_BACKEND=tensorflow`,
selected before imports. They use native Torch placement or a TensorFlow device
scope, and pass dtype to the Keras constructor.

## Contract

`KerasHubRetinaNetDetect(metadata, **kwargs)` accepts the resolved model schema. Config and
checkpoint overrides must match the chosen architecture. `forward(images,
prompt=None, native=False, **kwargs)` returns original model forward output
in native mode and managed Detection frames otherwise. `predict()` owns media
loading, batching, streaming and result collection. Class-name prompts are validated against the class map; conversion does not
filter detections. Use Detections.keep explicitly to select labels. Native mode preserves the backend's original
payload and its object identity.

## Errors

Optional dependency failures raise ImportError. Unsupported device overrides,
pipeline configurations or input shapes raise ValueError.
Framework loading and inference exceptions propagate.

## Example and tests

- [Runnable example](../../../examples/models/keras_hub_retinanet.py)
- [Regression tests](../../../test/models/test_additional_backends.py)
- [Setup and complete usage](../execution/additional-backends.md)
