# Native model execution and backend compatibility

`Detector` owns batching, streaming, preprocessing traces, metadata and standardized
outputs. Concrete wrappers own their native inference and result conversion.
The former `models/backend` package has been removed. Old imports from
`klygo.models.backend` must migrate; custom Detector convenience methods remain
supported.

Concrete model implementations live in `klygo/models/detection/detectors/`.
The shared `base.py`, `hooks.py`, `functional.py`, `results.py` and `_labels.py`
remain in `detection/`. The private Keras runner lives beside its concrete
implementations in `detectors/_keras_detector.py`.

Public class imports and registry IDs are unchanged:

```python
from klygo import models
from klygo.models.detection import YOLODetect, DFineDetect

model = models.load("ultralytics/yolov8n")
```

Direct implementation imports use `klygo.models.detection.detectors.<module>`.

`models.detection.functional.source_size(image)` is the public image-size helper
shared by results and native adapters. It returns `(width, height)` for PIL,
LazyImage and HW/HWC arrays, preferring array shape over NumPy's scalar `size`.
Sources without shape/size metadata return `None`; CHW/batched layouts require
an explicit conversion or size before calling the helper.

Output hooks only normalize native payloads and call build_detections. They do
not apply confidence/class thresholds, NMS, clipping or top limits. Native model
postprocessing is preserved; additional filtering is explicit through Detections
operations such as keep and transform(post.threshold(...), post.nms(...)).
Padding and invalid geometry are still handled as part of format normalization.

## Prompt and vocabulary contract

`model.names` is the fixed, original vocabulary for a closed detector. Open and
free-form detectors expose `{}`. Prediction, forward, warmup and benchmark never
change this mapping. Use **result.names** for the effective prediction vocabulary.
The redundant `original_names` model attribute has been removed.

| Kind | model.names | Result vocabulary | ID assignment |
| --- | --- | --- | --- |
| Closed (`ClassPrompt`) | Full native mapping | Classes actually detected | Original native IDs, preserving gaps |
| Open (`TextPrompt`, `GroundingPrompt`, `LocateAnythingPrompt`) | `{}` | Classes actually detected | First-occurrence prompt order |
| Generated (`TaskPrompt`, e.g. Florence-2) | `{}` | Classes actually detected | First appearance in logical input order |

```python
from klygo.models.detection.hooks import ClassPrompt, GroundingPrompt

fixed = {0: "person", 2: "car"}
names, class_ids = ClassPrompt().prepare("car", names=fixed)
assert names == {2: "car"}
assert class_ids == [2]
names, text = GroundingPrompt().prepare(" DOG. cat, dog ")
assert names == {0: "dog", 1: "cat"}
assert text == "dog . cat."
```

Existing normalization is unchanged: surrounding whitespace/trailing grounding
periods are stripped; spaces inside labels are preserved; ClassPrompt matches
case-insensitively unless case_sensitive=True. Open labels are lowercased and
deduplicated by default. Closed labels/IDs outside the fixed map raise ValueError.
Open backend IDs/labels outside the effective prompt also raise ValueError; no
new label is invented to hide a mapping error. Native payloads bypass conversion.

Omitting a prompt reuses remembered configuration. Explicit None selects the
backend default or raises the existing required-prompt error. YOLO-World captures
its actual checkpoint defaults in model metadata as `default_classes`; custom
checkpoints never silently reset to COCO. Model configuration does not store
session-generated labels. Florence task tokens such as `<OD>` are not class labels.

Generated labels get stable IDs across batches and frames within one prediction.
Each frame.names contains only its detected classes; empty frames return {}.
Collection names is the union of actual detections (consumed frames so far for a
lazy stream). IDs are preserved, never renumbered when a class is absent. Another
predict call starts a fresh generated-label mapping. Packed output uses the same IDs.
Returned mapping dictionaries can be edited without changing the model or session.

YOLO-World compares ordered native classes under the prediction lock. An exclusive
stream sets its classes at most once when they change; batches do not restore a
previous native vocabulary. Interleaved streams reapply their own classes under
lock. Benchmark and warmup restore native state and remembered configuration at
their boundary. Native lazy YOLO-World results use an iterator guard and a private
Ultralytics predictor facade sharing the weights, avoiding its lock across yields;
yielded native result objects are preserved without conversion. Direct changes to
the raw backend outside Klygo are the caller's responsibility.

## Responsibilities

| Location | Responsibility |
| --- | --- |
| `models/detection/base.py` | Managed pipeline and optional prediction-session lifecycle |
| `models/detection/detectors/ultralytics_yolo.py`, `ultralytics_yolo_world.py` | Native Ultralytics calls and predictor reuse |
| `models/detection/detectors/huggingface_grounding_dino.py`, `huggingface_locate_anything.py` | Transformers inputs and output-device alignment |
| `models/detection/detectors/torchvision_faster_rcnn.py` | Native Torchvision inputs, inference and results |
| `models/_frameworks/` | Private framework-specific conversion helpers shared by related models |
| `models/runtime/` | Lazy Torch/Keras device, precision, inference context, barriers and cache management |
| `models/_compat.py` | Historical custom-wrapper convenience dispatch |
| `models/execution/` | Thin aliases for existing imports |

New custom models only need to implement `forward(images, prompt=None)` and return
one standardized detection per image. Calling `self.cast_inputs`,
`self.run_inference` or `self.format_results` is optional; existing custom models
using those methods keep their previous framework behavior.

## Optional prediction sessions

A wrapper may override the private context-manager hook
`_prediction_session(options)` and yield an inference callable accepting
`images` and `prompt`. Managed prediction opens it once for all batches. A lazy
stream opens it on consumption and closes it on exhaustion, explicit close or
inference failure. The default yields `self.forward`; old custom Ultralytics
wrappers also retain transparent predictor preparation. The options argument
contains the resolved metadata for that prediction; hooks should read it rather
than relying on mutable global configuration. Session state should be local to
the context so interleaved streams do not overwrite each other.

YOLO's predictor optimization remains in its wrapper's session setup. Other
frameworks may use the same hook for their own preparation; no model is required
to implement an optimization hook. Native source decoding retains the backend's
own lifecycle.

## Migration

Use [Detector convenience methods and runtime helpers](api/common.md) or own
native inference in a wrapper. Framework guides:

- [Ultralytics](api/ultralytics.md)
- [Hugging Face](api/huggingface.md)
- [Torchvision](api/torchvision.md)
- [Keras](api/keras.md)

Accelerator lifecycle helpers also live in `klygo.models.runtime`. Importing that
module does not import Torch, Keras, Transformers or Ultralytics. Engines are
loaded only when selected. Framework-specific detection helpers are private
implementation details, not additional requirements for custom models.
