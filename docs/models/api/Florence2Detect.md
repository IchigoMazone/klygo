# `Florence2Detect`

Loads the built-in Transformers Florence-2 model and native processor from
`florence-community/Florence-2-base`, using the converted checkpoint recommended
by Transformers documentation. No remote-code model implementation is required.

```python
from klygo import models

detector = models.load("florence-2-base")
results = detector.predict("image.jpg", verbose=False)
```

## Contract

Native output is the original generate result, including GenerateOutput
when return_dict_in_generate is enabled. Managed output parses OD, dense region
captioning and caption-to-phrase grounding into scoreless detection frames.
`device_map` is passed to from_pretrained; device placement is not overridden
when device_map is configured. Generation defaults live in models.json.

TaskPrompt marks task/text prompts as non-label prompts. Detector preserves
case-sensitive task tokens and structured text; Florence2Detect only defines
`__init__` and `forward`. One output-hook call always receives `native=native`.
Native skips both batch_decode and post_process_generation for tensor and
GenerateOutput return types alike.

## Setup and verification

Install `klygo[florence2]`.
Optional dependency errors raise ImportError; invalid sizes, anchors or tasks
raise ValueError. Checkpoint and native framework errors propagate.

- [Runnable example](../../../examples/models/huggingface_florence2.py)
- [Native architecture and VLM guide](../execution/native-architectures.md)
- [Regression tests](../../../test/models/test_native_architectures.py)
