# Hugging Face native execution

Grounding DINO and Locate Anything own input casting, native execution and output-device alignment.

The former `klygo.models.backend.huggingface` import has been removed. Use a registered
model through `models.load`, or define a `models.Detector` subclass that owns
its native framework calls. Return standardized frames using
`outputs.build_detections(images, formatted, names=self.names)`.

[Detector convenience helpers](common.md) remain optional. Accelerator lifecycle
operations live in `models.runtime`, and reusable detection conversion stays
private beside the concrete wrappers.

See [execution responsibilities and prediction sessions](../README.md),
[Detector](../../api/Detector.md), and the
[four-framework smoke workflow](../../../integration/native-execution-smoke.md).

## Grounding DINO loader

The wrapper reads `metadata.model` directly. `dtype` and `device_map` pass
unchanged to `from_pretrained`; no dtype alias or cached private runtime fields
are needed in its constructor. `.to(device)` runs only when `device_map` is
None. A weights override retains the registered architecture config and
processor. See [GroundingDinoDetect](../../api/GroundingDinoDetect.md) and its
[runnable example](../../../../examples/models/huggingface_grounding_dino.py).

## Locate Anything loader

Locate Anything uses the same direct metadata and native string-dtype flow.
Its custom integration retains CUDA-only validation, Transformers 4.57.1,
explicit remote-code consent, full commit revisions and processor callback
checks. Dtype/device-map options reach only the model loader; config, tokenizer
and processor share the appropriate loading arguments. See the
[Locate Anything guide](../../locate-anything.md).
