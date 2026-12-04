# `Detectron2FasterRCNNDetect`

```python
from klygo import models

detector = models.load("detectron2-faster-rcnn-r50-fpn")
results = detector.predict("image.jpg", threshold=0.4)
```

This Detector subclass builds the concrete architecture described in the
[backend guide](../execution/additional-backends.md). Its registered defaults
load official pretrained weights. Keras models require KERAS_BACKEND to be set
before imports and the selected engine to be installed.

## Contract

`Detectron2FasterRCNNDetect(metadata, **kwargs)` accepts the resolved model schema. Config and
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

- [Runnable example](../../../examples/models/detectron2_faster_rcnn.py)
- [Regression tests](../../../test/models/test_additional_backends.py)
- [Setup and complete usage](../execution/additional-backends.md)
