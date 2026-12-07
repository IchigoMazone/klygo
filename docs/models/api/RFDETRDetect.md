# `RFDETRDetect`

```python
from klygo import models

detector = models.load("rfdetr/nano", device="cpu")
results = detector.predict("image.jpg", prompt=" PERSON . ", verbose=False)
```

Registered names: `rfdetr/base`, `rfdetr/nano`, `rfdetr/small`, `rfdetr/medium`, `rfdetr/large`.

## Contract

`RFDETRDetect(metadata, **kwargs)` inherits `models.Detector`. The `model` group
contains construction options, a device and optional weights. Class names come
from the native model. `forward(images,
prompt=None, native=False, **kwargs)` delegates preprocessing and postprocessing to
the upstream predictor. `native=True` returns supervision.Detections for a single image, or the original list for a batch without copying or conversion.
Managed calls return Detection frames; public `predict()` collects them as Detections.

`names` preserves the complete fixed native vocabulary and its original IDs.
Prompt selection does not change model names; use managed result names for outputs.
Class prompts validate names/IDs but do not add an extra output filter. Select
result classes explicitly with `results.copy().keep(["person"])`. Output hooks
convert geometry, scores and IDs, without thresholding, NMS or clipping.

## Configuration and errors

Install `klygo[rfdetr]` separately; importing core Klygo does not load the backend.
`weights` accepts a native compatible checkpoint. Native loader/inference errors
propagate, and invalid class prompts raise ValueError. Loading a local checkpoint
uses the registered architecture, not an architecture inferred from its filename.
See [setup and native options](../execution/additional-backends.md).

## Examples and validation

- [Runnable example](../../../examples/models/roboflow_rf_detr.py)
- [Contract tests](../../../test/models/test_prediction_backends.py)
- [Overview notebook](../../../tutorials/models/Document_Models_Overview.ipynb)
- [Upstream API](https://rfdetr.roboflow.com/learn/run/detection/)

RF-DETR 1.13.x is supported. `weights` maps to `pretrain_weights`; explicitly
setting `pretrain_weights=None` constructs random weights. Native COCO IDs remain
sparse (dog is 18); custom checkpoints may use contiguous IDs. Native `post_shape`
and `post_antialias` options pass through unchanged. Requested device/dtype values remain in `metadata["model"]`. Explicit dtype is
passed unchanged to the native precision predictor; inspect that predictor for
its current parameters.

With an explicit dtype, `detector.model` is the native `RFDETRInference` snapshot.
The construction model is released; Klygo does not retain a second set of weights.
Without a dtype override, `detector.model` is the original RFDETR model. Native
results retain their object identity in both cases.
