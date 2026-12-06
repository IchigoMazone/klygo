# `SuperGradientsYOLONASDetect`

```python
from klygo import models

detector = models.load("super-gradients/yolo-nas-s", device="cpu")
results = detector.predict("image.jpg", prompt=" PERSON . ", verbose=False)
```

Registered names: `super-gradients/yolo-nas-s`, `super-gradients/yolo-nas-m`, `super-gradients/yolo-nas-l`.

## Contract

`SuperGradientsYOLONASDetect(metadata, **kwargs)` inherits `models.Detector`. The `model` group
contains construction options, a device and optional weights. Class names come
from the native model. `forward(images,
prompt=None, native=False, **kwargs)` delegates preprocessing and postprocessing to
the upstream predictor. `native=True` returns ImagesDetectionPrediction without copying or conversion.
Managed calls return Detection frames; public `predict()` collects them as Detections.

`names` preserves the complete fixed native vocabulary and its original IDs.
Prompt selection does not change model names; use managed result names for outputs.
Class prompts validate names/IDs but do not add an extra output filter. Select
result classes explicitly with `results.copy().keep(["person"])`. Output hooks
convert geometry, scores and IDs, without thresholding, NMS or clipping.

## Configuration and errors

SuperGradients must be provisioned separately (see the dependency conflict below); importing core Klygo does not load the backend.
`weights` accepts a native compatible checkpoint. Native loader/inference errors
propagate, and invalid class prompts raise ValueError. Loading a local checkpoint
uses the registered architecture, not an architecture inferred from its filename.
See [setup and native options](../execution/additional-backends.md).

## Examples and validation

- [Runnable example](../../../examples/models/super_gradients_yolo_nas.py)
- [Contract tests](../../../test/models/test_prediction_backends.py)
- [Overview notebook](../../../tutorials/models/Document_Models_Overview.ipynb)
- [Upstream API](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md)

SuperGradients 3.7.1 pins NumPy <=1.23 and older ONNX dependencies. Use an
isolated Python 3.10 environment. Custom checkpoints without processing metadata
need `model_processing` for the native `set_dataset_processing_params` API and
may need `names`. Standard `threshold` maps to native `conf`; `iou` and other
`post_` options remain in native prediction.

SuperGradients 3.7.1 pins NumPy <=1.23, conflicting with Klygo NumPy >=2.
There is no resolver-compatible SuperGradients extra. This adapter is experimental
until upstream dependencies are updated; see the backend guide for manual setup.
