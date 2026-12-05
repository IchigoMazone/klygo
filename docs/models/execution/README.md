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

Class-label prompt hooks expose `normalize(prompt)` and
`prepare(prompt, names=original_names)`. `prepare` returns `(names, model_prompt)`:

| Hook | Names | Model prompt |
| --- | --- | --- |
| `ClassPrompt` | Selected original labels with their original IDs | Class IDs, or None for all |
| `TextPrompt` | Prompt labels numbered from zero | Normalized label list |
| `GroundingPrompt` | Prompt labels numbered from zero | Formatted grounding text |
| `LocateAnythingPrompt` | Validated prompt labels numbered from zero | Normalized label list |

```python
from klygo.models.detection.hooks import ClassPrompt, GroundingPrompt

original_names = {0: "person", 2: "car"}
names, class_ids = ClassPrompt().prepare("car", names=original_names)
assert names == {2: "car"}
assert class_ids == [2]

names, text = GroundingPrompt().prepare(" DOG. cat, dog ")
assert names == {0: "dog", 1: "cat"}
assert text == "dog . cat."
```

Label hooks strip surrounding whitespace and trailing grounding periods while
preserving spaces within labels such as `traffic light`. `ClassPrompt` matches
case-insensitively by default; `case_sensitive=True` opts into exact casing.
The selected names retain the spelling and IDs from the original vocabulary.

Fixed-vocabulary wrappers keep `original_names` for decoding every native class
ID. Their `names` contains only the selected prompt labels. `prompt=None` restores
the original vocabulary; omitting the prompt reuses the remembered selection.
Open-vocabulary hooks lowercase text labels and deduplicate by default. Both
`__call__` and `prepare` honor `deduplicate=False`. Required prompts reject None.
YOLO-World accepts None and restores its original vocabulary through `TextPrompt`.

`Detector` delegates prompt normalization and vocabulary selection to the hook.
Only the concrete wrapper calls native APIs such as `set_classes`. Results may
contain labels outside the prompt if the native model returns them; conversion
preserves their IDs and does not add them back into `model.names`. Additional
class filtering remains an explicit operation on detections.

`TaskPrompt`, `InstructionPrompt` and `BoxReferencePrompt` carry task tokens,
instructions or visual references. They retain their own return contracts and
do not create a class vocabulary from those inputs.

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
