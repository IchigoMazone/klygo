# `GroundingDinoDetect`

```python
from klygo import models

model = models.load(
    "huggingface/grounding-dino-tiny",
    dtype="float16",
    device_map="auto",
)
results = model.predict("image.jpg", prompt=["cat", "dog"], verbose=False)
```

Registered names are `huggingface/grounding-dino-tiny` and
`huggingface/grounding-dino-base`.

## Contract

`GroundingDinoDetect(metadata, **kwargs)` reads model, processor and post options
from metadata. Its constructor passes `dtype` and `device_map` unchanged to the
native Transformers loader. Dtype strings are not converted to `torch.dtype` or
renamed to `torch_dtype`. When `device_map` is None, `.to(device)` is called;
`device=None` leaves an ordinary Torch model unchanged. With a device map,
manual `.to()` is skipped. Simultaneous non-None device and device_map requests
are rejected by Detector.

`weights` selects a compatible checkpoint. If supplied, the config still comes
from the registered native `model_id`, as does the processor. Loader-only
options are excluded from the native forward call.

`forward(images, prompt, native=False, **kwargs)` prepares normalized grounding
text and processor tensors using existing hooks. Native mode returns the exact
upstream model output without processor postprocessing. Managed mode calls the
native grounded postprocessor with configured thresholds, then converts its
output using GroundedDetectionOutput. Names remain the normalized prompt labels.

Invalid prompts raise ValueError. Native loading and inference errors propagate.
Install `klygo[transformers]`; device-map strategies may also need Accelerate.

## Examples and verification

- [Runnable example](../../../examples/models/huggingface_grounding_dino.py)
- [Text-detector contracts](../../../test/models/test_text_detectors.py)
- [Loader option contracts](../../../test/models/test_load_runtime.py)
- [Hugging Face execution guide](../execution/api/huggingface.md)

This refactor was checked for syntax and documentation consistency. Model tests
and pretrained inference were not run for this change.
