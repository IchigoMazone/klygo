# `MMDetRTMDetDetect`

```python
from klygo import models

detector = models.load("mmdet/rtmdet-tiny")
results = detector.predict("image.jpg", threshold=0.4)
```

Registered names: `mmdet/rtmdet-tiny`, `mmdet/rtmdet-s`, `mmdet/rtmdet-m`, `mmdet/rtmdet-l`, `mmdet/rtmdet-x`.

This Detector subclass builds the concrete architecture described in the
[backend guide](../execution/additional-backends.md). Its registered defaults
load official pretrained weights.

## Contract

`MMDetRTMDetDetect(metadata, **kwargs)` accepts the resolved model schema. The native `model_id` selects the model-zoo entry or local config path;
checkpoint overrides must match that architecture. `forward(images,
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

- [Runnable example](../../../examples/models/mmdet_rtmdet.py)
- [Regression tests](../../../test/models/test_additional_backends.py)
- [Setup and complete usage](../execution/additional-backends.md)

Architecture configuration is selected by `model_id`, without a separate
`model.config` field. Class names come directly from native `dataset_meta`.
