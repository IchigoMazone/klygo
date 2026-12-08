# `DETRDetect`

Closed-vocabulary Hugging Face DETR uses the existing `ClassPrompt`,
`HuggingFaceTensorInput` and `DetectionOutput` hooks.

| `models.load` name | Native checkpoint | Backbone |
| --- | --- | --- |
| `huggingface/detr-resnet-50` | `facebook/detr-resnet-50` | ResNet-50 |
| `huggingface/detr-resnet-101` | `facebook/detr-resnet-101` | ResNet-101 |
| `huggingface/detr-resnet-50-dc5` | `facebook/detr-resnet-50-dc5` | ResNet-50 DC5 |
| `huggingface/detr-resnet-101-dc5` | `facebook/detr-resnet-101-dc5` | ResNet-101 DC5 |

```python
from klygo import models

detector = models.load("huggingface/detr-resnet-50", device="cpu", dtype="float32")
results = detector.predict("image.jpg", prompt=["person", "car"], verbose=False)
raw = detector.predict("image.jpg", native=True, verbose=False)
```

`DETRDetect(metadata, **kwargs)` loads the native image processor and model.
`device`, `dtype`, `device_map` and `weights` follow the shared HF loading contract.
Dtype strings pass through to Transformers; manual `.to(device)` is skipped when
`device_map` is configured. Do not combine a non-None device and device_map.
`weights` selects a complete Hugging Face checkpoint repository or a directory
saved with `save_pretrained()`, including model config, weights and processor
config. Both loaders use `weights or model_id`; the replacement checkpoint owns
its architecture, class count, preprocessing and `id2label`. No registered COCO
config is forced onto custom weights. A standalone state_dict file is not this
checkpoint format.

`forward(images, prompt=None, native=False, **kwargs)` always calls the native
`post_process_object_detection` with `threshold` (default 0.25). Native mode
returns that exact list of per-image dictionaries containing tensor boxes,
scores and labels. Managed mode converts it to Detection frames without adding
thresholding or NMS in the output hook.
ClassPrompt validates labels/IDs against the fixed vocabulary; it does not
change native DETR logits or filter output records. Use `results.keep(...)` for
explicit class selection. `model.names` retains the checkpoint's complete
`id2label` mapping. Result names contain only detected classes. Sparse native IDs are preserved.

Install `klygo[transformers]` and the native DETR backbone dependency `timm`.
Device-map strategies may also require Accelerate. Native loading and inference
errors propagate. Raw/native/managed benchmark comparisons include separate
processor, transfer, native call, native postprocessing and conversion stages.

- [Runnable example](../../../examples/models/huggingface_detr.py)
- [Contract tests](../../../test/models/test_huggingface_detr.py)
- [Official DETR documentation](https://huggingface.co/docs/transformers/model_doc/detr)
