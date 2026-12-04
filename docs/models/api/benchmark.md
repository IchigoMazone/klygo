# models.benchmark

Run a finite model manifest sequentially by delegating to each loaded model's
`benchmark()` method. The orchestrator does not implement prediction or timing.

## Signature

```python
models.benchmark(
    model_ids=None, *, source=None, preset="compatibility", video_source=None,
    modules=None, seed=42, save=None, resume=False, load_options=None,
    allow_remote_code=False, timeout=600, verbose=True, **kwargs,
)
```

`model_ids` accepts load names or loaded `BaseModel` wrappers implementing the
benchmark contract. Omission expands the current registry into 37 concrete
candidates; wildcard patterns and arbitrary checkpoint paths are not enumerated.
Registry presence does not guarantee upstream checkpoint availability.

String model sources run in sequential spawned processes. `timeout` is a finite
positive deadline per job, including loading. Loaded wrappers run in the caller;
they have no hard timeout and remain caller-owned. Scripts using string sources
must call the API inside `if __name__ == "__main__":`.

`load_options` maps individual string load names to loading keyword dictionaries;
it cannot reconfigure an already-loaded wrapper. Use it
to declare device and dtype before the run. There is no automatic precision or
device fallback. `allow_remote_code=True` explicitly permits the pinned Locate
Anything implementation; the model still requires its isolated dependency set
and CUDA. A failed network request is not automatically a missing model.

`kwargs` forwards instance arguments such as `iterations`, `warmup`, `prompt`, and
registered inference options. `source`, `video_source`, `modules`, and `seed` are
forwarded for compatibility. `preset=None` selects the legacy latency benchmark.
Application and representative presets are not implemented.

## Single-model API

```python
detector.benchmark(
    source=None, prompt=..., iterations=None, warmup=None, *, preset=None,
    video_source=None, modules=None, seed=42, save=None, resume=False,
    verbose=True, **kwargs,
)
```

With `preset=None`, omitted counts resolve to 20 measured iterations and five
warmups. Existing positional calls remain supported. The method resolves images
before timing and returns `latency_avg_ms`, `latency_median_ms`, `latency_p95_ms`,
`fps`, `images_per_iteration`, `measurement_scope`, and effective configuration.
Latency is per complete iteration, not per image. Loaded Torch CUDA devices are
synchronized around timing; other asynchronous backend synchronization is not
claimed. This API does not accept stream, scheduling, or sampling controls.

With `preset="compatibility"`, omitted counts resolve to one execution and zero
warmups. Other counts are rejected. The supplied finite source must contain 16
images. If omitted, the engine generates 16 synthetic RGB images; these inputs
establish API compatibility, not detection accuracy. An omitted video creates a
32-frame MJPEG AVI. A supplied video must decode to exactly 32 frames.

## Compatibility modules

`modules=None` selects all modules. Pass a sequence to rerun a focused group:

| Module | Cases |
| --- | --- |
| `loading` | Effective model information |
| `modes` | All eight native/stream/packed combinations |
| `sources` | PIL, NumPy, path, directory, indexed and lazy media |
| `batching` | Managed batch 2 smoke test |
| `scheduling` | Workers 2 and prefetch 2 separately |
| `sampling` | Video stride 2 and maximum five frames |
| `prompts` | Baseline, remembered prompt, explicit clearing or required-prompt error |
| `outputs` | 16 images, 32 video frames, packed parity |
| `preprocessing` | Resize trace and original output size |
| `state` | Latency isolation and rejection of a locked model group |
| `device_map` | Independent Hugging Face `device_map="auto"` reload and inference |
| `cleanup` | Early stream close followed by another prediction |

The device-map reload temporarily coexists with the original loaded model. It
needs sufficient memory and does not establish multi-GPU correctness on one GPU.

### NSP contract

| native | stream | packed | Result |
| --- | --- | --- | --- |
| False | False | False | Managed materialized output |
| False | False | True | Managed packed output |
| False | True | False | Managed lazy stream |
| False | True | True | Expected ValueError |
| True | False | False | Original backend payload |
| True | False | True | Expected ValueError |
| True | True | False | Expected ValueError |
| True | True | True | Expected ValueError |

Native tests use in-memory images, so backends without a native file decoder can
participate. Backend-specific native streaming is separate from Klygo streaming.

The suite scopes Python, NumPy and available Torch RNG state and prediction
configuration. This is not a promise of bitwise determinism for every backend.
It does not change model dtype, compare accuracy, or perform a precision sweep.

## Returns and persistence

Both suite APIs return dictionaries with `schema_version`, `manifest`, `cases`,
`counts`, `complete`, and `passed`. The multi-model report also returns `coverage`.
Each case has an ID and explicit status. `complete` means all scheduled jobs
finished reporting, not that every model passed.

Statuses include `PASS`, `EXPECTED_ERROR`, `FAIL`, `UNSUPPORTED`,
`SKIPPED_ENVIRONMENT`, `SKIPPED_NOT_FOUND`, `SKIPPED_POLICY`, `OOM`, `TIMEOUT`, and
`INTERRUPTED`. A non-Hugging-Face device-map case is unsupported. Unexpected
backend errors remain failures. Aggregate `passed` requires every model job to
pass; skipped models remain in coverage.

`save` is a directory under `artifacts/` or a temporary workspace. Checkpoints are
published through atomic `files.save()` after every case. Model input content,
configuration, versions and model-source code identify a run. Instance manifests
also fingerprint loaded state dictionaries or variables when available; opaque
backends and partially offloaded states have incomplete weight identity and require unchanged external
weights when resuming. Credential fields are hashed rather than saved directly.

Use `resume=True` with the same inputs and configuration. Successful and expected
error cases are reused; failed, interrupted and skipped cases are retried.
Successful aggregate model jobs are reused without loading them again. A new
configuration or changed input requires a new run directory. Use one writer per
directory; do not run simultaneous resume jobs into the same directory.

Progress updates one display in Colab/IPython or a rolling terminal line.
Python backend output and case events are
captured in rotating logs: at most five files of 5 MiB per logger. Reports are
retained separately. Native-library output that writes directly to operating
system file descriptors is outside Python redirection. Persist the run directory
to durable storage to survive a complete Colab runtime loss; automatic Drive
mounting or cloud upload is not provided.

## Executable offline example

```python
from klygo import models
from klygo.models.detection import results as outputs

class EmptyDetector(models.Detector):
    def __init__(self):
        super().__init__(metadata={"model_id": "offline", "flags": {"post": True},
                                   "post": {}}, backend="Custom")

    def forward(self, images, prompt=None, native=False, **kwargs):
        records = [{"boxes": [], "scores": [], "labels": []} for _ in images]
        return records if native else outputs.build_detections(images, records)

detector = EmptyDetector()
single = detector.benchmark(preset="compatibility", modules=["modes"], verbose=False)
suite = models.benchmark([detector], modules=["modes"], verbose=False)
print(single["counts"], suite["coverage"])
```

For installed real backends, run this from a guarded script or Colab:

```python
from klygo import models

if __name__ == "__main__":
    report = models.benchmark(
        ["yolov8n.pt", "grounding-dino-tiny"],
        source="artifacts/benchmark_inputs/images_16",
        video_source="artifacts/benchmark_inputs/video_32f.mp4",
        load_options={"yolov8n.pt": {"device": "cuda:0"},
                      "grounding-dino-tiny": {"model_device": "cuda:0"}},
        save="artifacts/benchmarks/compatibility_001",
    )
```

## Errors and related resources

Invalid presets, module names, counts, input sizes, duplicate models, deadlines,
or incompatible resume manifests raise `ValueError` or `TypeError`. An existing
checkpoint without `resume=True` raises `FileExistsError`. Model load/inference
failures are represented as job or case outcomes.

- [Runnable example](../../../examples/models/benchmark.py)
- [Tests](../../../test/models/test_benchmark.py)
- [Detector reference](Detector.md)
- [Tutorial](../../../tutorials/models/Document_Models_Benchmark.ipynb)
- [Performance evaluation criteria](../BENCHMARK_CRITERIA.md)
