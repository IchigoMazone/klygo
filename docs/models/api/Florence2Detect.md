# `Florence2Detect`

Loads the built-in Transformers Florence-2 model and native processor from
`florence-community/Florence-2-base` or `florence-community/Florence-2-large`,
using the converted checkpoints recommended by Transformers documentation. No
remote-code model implementation is required.

Registered names: `huggingface/florence-2-base`, `huggingface/florence-2-large`.

```python
from klygo import models

detector = models.load("huggingface/florence-2-base", dtype="auto", device_map="auto")
results = detector.predict("image.jpg", verbose=False)
```

## Contract

Native output is the original generate result, including GenerateOutput
when return_dict_in_generate is enabled. Managed output parses OD, dense region
captioning and caption-to-phrase grounding into scoreless detection frames.
The constructor reads `metadata.model` directly. `dtype` and `device_map` pass
unchanged to `from_pretrained`, including string dtypes such as `"float16"` or
`"auto"`; there is no conversion to `torch_dtype` or a Torch dtype object.
`weights` selects the checkpoint. When `device_map` is None, initialization
calls `.to(options["device"])`; `device=None` leaves an ordinary Torch model's
placement unchanged. When a device map is supplied, `.to()` is skipped so native
dispatch/offload placement is preserved. `.eval()` runs in either case. Passing
both `device` and `device_map` is rejected by Detector. Generation defaults live
in models.json.

TaskPrompt marks task/text prompts as non-label prompts. Detector preserves
case-sensitive task tokens and structured text; Florence2Detect only defines
`__init__` and `forward`. One output-hook call always receives `native=native`.
Native skips both batch_decode and post_process_generation for tensor and
GenerateOutput return types alike.

## Setup and verification

Install `klygo[florence2]`.
Optional dependency errors raise ImportError; invalid task prompts or
conflicting placement options raise ValueError. Checkpoint and native framework errors propagate.

- [Runnable example](../../../examples/models/huggingface_florence2.py)
- [Native architecture and VLM guide](../execution/native-architectures.md)
- [Regression tests](../../../test/models/test_native_architectures.py)
