# `Detectron2FasterRCNNDetect`

```python
from klygo import models

detector = models.load("detectron2/faster-rcnn-r50-fpn", device="cpu", dtype="float32")
results = detector.predict("image.jpg", threshold=0.4)
```

Registered names: `detectron2/faster-rcnn-r50-fpn`, `detectron2/faster-rcnn-r101-fpn`, `detectron2/faster-rcnn-x101-fpn`.

This Detector subclass builds the concrete architecture described in the
[backend guide](../execution/additional-backends.md). Its registered defaults
load official pretrained weights.

## Contract

`Detectron2FasterRCNNDetect(metadata, **kwargs)` accepts the resolved model schema. The native `model_id` is the model-zoo config name;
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

- [Runnable example](../../../examples/models/detectron2_faster_rcnn.py)
- [Regression tests](../../../test/models/test_additional_backends.py)
- [Setup and complete usage](../execution/additional-backends.md)

Device and dtype are read directly from `metadata.model`; the wrapper does not
copy them into private runtime fields or rewrite the metadata dtype. String
dtypes are converted to `torch.dtype` only in the native `.to()` call. `None`
keeps the original precision. The device is also supplied to the native config
before `build_model`, which already places parameters during construction.
`device_map` is unsupported. This adapter's tests exercise real Torch parameters
with mocked Detectron2 dependencies; pretrained Detectron2 inference requires
its optional installation and checkpoint.

There is no duplicate `model.config` or default `model.names` field. Names come directly
from `MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes`. This model-zoo
adapter uses that vocabulary directly.

The wrapper resolves the config directly through `model_zoo.get_config_file`.
It does not inspect whether the ID names a local file. Default weights use
`model_zoo.get_checkpoint_url`; explicit `weights` bypass that lookup.
