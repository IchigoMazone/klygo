# Native Torch/Keras architectures and Florence-2

All three implementations live in `klygo/models/detection/detectors/`; public
class imports remain `from klygo.models.detection import ...`.

| Registry ID | Class | Native implementation |
| --- | --- | --- |
| `torch-tiny-yolov2-voc` | `TorchTinyYOLOV2Detect` | torch.nn, without Torchvision |
| `keras-tiny-yolov2-voc` | `KerasTinyYOLOV2Detect` | keras.layers, without KerasHub/CV |
| `florence-2-base` | `Florence2Detect` | Transformers Florence2ForConditionalGeneration |

## Tiny YOLOv2

The Torch and Keras networks follow the official
[Darknet Tiny YOLOv2 VOC configuration](https://github.com/pjreddie/darknet/blob/master/cfg/yolov2-tiny-voc.cfg):
nine convolutions, eight batch-normalization layers, leaky ReLU, five stride-two
pools, one stride-one pool and 125 output channels for five anchors/20 VOC classes.
The implementation is an inference architecture; no training loss or trainer is
included. Architectures are built with random parameters unless weights are supplied.

```python
from klygo import models

detector = models.load("torch-tiny-yolov2-voc", weights="trained.pt", device="cpu")
results = detector.predict("image.jpg", prompt=["person"], threshold=0.4)
raw_dense = detector.predict("image.jpg", native=True)
```

Torch weights must be a compatible state_dict, as saved by
`torch.save(detector.model.state_dict(), path)`. Keras weights must match
`detector.model.save_weights("trained.weights.h5")`. Original Darknet binary
weights and arbitrary Ultralytics checkpoints are not interchangeable with these formats.

```python
import os
os.environ["KERAS_BACKEND"] = "torch"  # alternatively tensorflow or jax

from klygo import models

detector = models.load("keras-tiny-yolov2-voc", weights="trained.weights.h5")
results = detector.predict("image.jpg", threshold=0.4, iou=0.5, max_detections=50)
```

Image processors are configured explicitly in each wrapper and passed to
`ImageBatchTransform`, which stacks RGB images. They stretch to image_size
(default 416) and scale values to [0, 1]. TorchImageInput handles NCHW/device/dtype;
KerasImageInput handles NHWC tensors on the selected engine. No Torchvision,
KerasHub or KerasCV architecture/processor is imported by either model file.

The two self-built architectures share a required native I/O contract:

- `ImageBatchTransform` produces RGB float32 NHWC batches with values in [0, 1].
  Resize and scaling are configured in its processor; invalid layouts/ranges
  raise ValueError. TorchImageInput changes layout/device for Torch; KerasImageInput
  creates the selected engine's tensor.
- Each model includes its own differentiable region head and returns a dense
  `(B, N, 4+C)` tensor: normalized xyxy coordinates followed by final per-class
  confidences. For VOC, C=20 and the last dimension is 24. Input size 416 gives
  N=13*13*5=845; input size 32 gives N=5.
- `DenseDetectionOutput()` reads that standard result directly. It scales boxes
  to source dimensions, filters scores/classes, runs class-aware NMS, clips boxes
  afterward and applies max_detections. Invalid shapes/nonfinite values or class
  scores outside [0, 1] raise ValueError. Pixel-coordinate dense payloads can use
  `DenseDetectionOutput(normalized=False)` explicitly.

```python
self.transform_hook = ImageBatchTransform(processor=processor)
self.output_hook = DenseDetectionOutput()
```

No model-specific output transform, callback or NumPy region decoder is needed
between the native model and the output hook. Native returns the same dense
tensor as a direct model call, before the hook's scaling/filtering/NMS. This
standard applies to the self-built models; upstream library wrappers retain
their original native return types.

The native return layout changed from convolution logits to dense predictions.
Checkpoint formats now include the native region head's anchor state; old
raw-logit-only checkpoints require conversion rather than silent partial loading.
Models still start with random parameters unless compatible trained weights
are supplied. Neither NMS nor label filtering is part of the native graph.

## Florence-2

Install `klygo[florence2]`. The adapter follows the current
[Transformers Florence-2 workflow](https://huggingface.co/docs/transformers/en/model_doc/florence2)
and uses the converted `florence-community/Florence-2-base` checkpoint.

```python
from klygo import models

detector = models.load("florence-2-base", device="cpu")
results = detector.predict("image.jpg")  # <OD>
grounded = detector.predict(
    "image.jpg",
    prompt={"task": "<CAPTION_TO_PHRASE_GROUNDING>", "text": "a red car"},
    max_new_tokens=256,
)
raw_generation = detector.predict("image.jpg", native=True)
```

Managed output supports `<OD>`, `<DENSE_REGION_CAPTION>` and
`<CAPTION_TO_PHRASE_GROUNDING>`, whose processor payload contains bboxes and labels.
These are scoreless detections; metadata records confidence_available=False.
Plain captions, segmentation and OCR are not silently converted to empty boxes;
unsupported managed tasks raise ValueError. Native may run other upstream tasks
and returns the original generate result before batch_decode/post_process_generation.

The native processor handles resizing and tokenization directly. Generation
defaults live in models.json, and per-call generation options are passed through.
Configure model loading with `model_device_map="auto"` (or `device_map="auto"`);
install Accelerate separately if required by that placement strategy. A device_map
prevents a subsequent manual `.to(device)` from overriding sharding.

## Verification

Regression tests execute real small-input Torch/Keras forward passes, transfer
the same weights between the native architectures, compare dense outputs, reload their
native checkpoint formats and verify managed/native behavior. They also check
analytic anchor geometry, NMS, class filtering and unchanged native identity.
The local native smoke runs cover Keras with TensorFlow and Torch engines; JAX
is not installed in this environment. Florence-2's built-in class and checkpoint
configuration are verified against the actual Hub config. Its loader, native
identity, mixed source sizes, task parsing and device_map
are checked with deterministic doubles; this does not validate pretrained accuracy.

## Suggested next additions

Native architecture candidates include YOLOv3-Tiny (multiple scales), SSD300
(default-box decoding), and CenterNet (heatmap decoding). Each needs its own
faithful architecture and matching trained checkpoints rather than renamed presets.
For VLMs, [KOSMOS-2](https://huggingface.co/docs/transformers/en/model_doc/kosmos2)
would add grounded entities, and
[Qwen2.5-VL](https://huggingface.co/docs/transformers/en/model_doc/qwen2_5_vl)
would add instruction-driven multimodal generation. Their output and coordinate
contracts should be implemented explicitly before exposing managed detections.
