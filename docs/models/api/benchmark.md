# models.benchmark

Run a finite model manifest sequentially by loading each candidate and delegating to its
`benchmark()` method. The orchestrator does not implement prediction or timing.

## Signature

```python
models.benchmark(
    model_ids=None, *, source=None, preset="compatibility", video_source=None,
    modules=None, seed=42, save=None, resume=False, load_options=None,
    device=None, dtype=None, device_map=None,
    allow_remote_code=False, raw=True, native=True, stream=True, packed=True,
    timeout=600, verbose=True,
    max_log_lines=25, log_interval=1, save_outputs=False, save_logs=True,
    log_timezone=None, log_color=False, cache=True, cache_dir=None, **kwargs,
)
```

`model_ids` accepts load names, paths to exported JSON, or reloadable metadata mappings. Omission expands the current registry into 67 concrete
candidates for compatibility; representative selects 13 concrete models, one per
library. Wildcard patterns and arbitrary checkpoint paths are not enumerated.
Registry presence does not guarantee upstream checkpoint availability.

Session-wide defaults can be configured optionally via `models.benchmark.config`
(shared by both `models.benchmark(...)` and `detector.benchmark(...)`; explicit
call arguments, including `None`, always take precedence). When `source` and
`video_source` are omitted in compatibility mode, Klygo downloads the default
compatibility archive via `files.download()` and caches it under `cache_dir`
(default `"."`) when `cache=True`.

Model sources run in sequential worker processes. `timeout` is a finite
positive deadline per job, including loading. Scripts must call the API inside
`if __name__ == "__main__":`. Use `model.benchmark()` to measure a model
that is already loaded in the current interpreter.

## Select a Python environment

By default, the benchmark resolves each model's environment profile. A registered
environment with that profile name supplies the job's Python and activation
variables. Models with an unregistered profile run in the current interpreter.
A single run can use multiple registered environments.

```python
from klygo import models

report = models.benchmark(
    ["ultralytics/yolov8n", "torch/tiny-yolov2-voc"],
    source="artifacts/benchmark_inputs/images_16",
    video_source="artifacts/benchmark_inputs/video_32f.mp4",
    device="cpu",
    modules=["loading"],
    save="artifacts/benchmarks/by-model-profile",
)
```

Use the instance's benchmark method to measure the loaded object in the caller. A registered target
that fails preflight reports SKIPPED_ENVIRONMENT for its jobs while other
targets continue. Benchmark gets its environment from the model's profile
or the already-loaded object.

Prepare the target environment with the same Klygo release and the model's
dependencies before running the benchmark. Klygo briefly leases each
registered environment to record its identity, then acquires a fresh lease
for each job and checks that the identity still matches. The lease is released
when that job exits, fails to start, times out, or is cancelled. The worker
loads the model and measures inference with the same preset implementation.
The per-job timeout includes worker startup and model loading. Inference timing is measured inside the worker.

Use a model ID or reloadable metadata and filesystem paths for inputs.
External job options must be JSON-compatible. For live models and in-memory
inputs such as images or arrays, call the instance's benchmark method. Klygo starts the
worker in Python isolated mode, so install Klygo and custom model modules into
the target environment.

When resuming an external run, Klygo compares the target interpreter, Klygo
build, dependency versions and runtime visibility with the checkpoint. The manifest records each
job's target in a multi-environment run. Start a new run directory if the
environment differs or the old checkpoint cannot verify the per-job target.

## Progress and durable logs

The notebook shows a bounded live view. Terminals retain events above a live
status line, and redirected output emits newline-delimited events. The live
header counts model jobs, while per-model completion lines count cases. If notebook
display fails, Klygo falls back to stream output. `verbose=False` suppresses
progress display. With `save` set and `save_logs=True`, `benchmark.log`
retains timestamped events independently of display and `max_log_lines`.
Carriage-return progress updates are coalesced. The coordinator reports file
write failures separately. Per-job checkpoints are updated as jobs run.
`summary.json` is written when the suite finishes.

Compatibility input preparation appears under DL, including supplied media,
verified cache hits, downloads, and failures. When NVIDIA telemetry is available,
VRAM lines follow each worker's final status and compare device-level memory
usage before the job and after worker exit. CUDA devices are matched by GPU UUID
when available. These numbers include any other processes using the same GPU.

## Runtime choices

`device`, `dtype`, `device_map` and `seed` accept a single configuration per model in
`preset="compatibility"` (L1): list/tuple runtime axes and seed sequences are
rejected before loading or downloading inputs, and a mapping-valued `device_map`
is treated as one configuration with effective `device=None`. Multi-runtime and
multi-seed grids remain supported in `preset="representative"` (L2) and `preset=None`.
In `preset="compatibility"`, strict boolean coverage flags `raw`, `native`,
`stream` and `packed` (all `True` by default) generate the $2^k$ RNSP matrix
and gate positive-mode coverage across all 12 modules. Note the distinction
between `stream` (Klygo-managed streaming in Native and Managed) and
`model_stream` (backend-owned streaming, which belongs strictly to `raw=True`
via `modes/raw_model_stream_off` and `modes/raw_model_stream_on`).

```python
report = models.benchmark(
    ["ultralytics/yolov8n", "huggingface/grounding-dino-tiny"],
    preset="representative",
    device=["cpu", "cuda:0"],
    dtype=["float32", "float16"],
    device_map=[None, "auto"],
    save="artifacts/benchmarks/runtime-grid",
)
for case in report["cases"]:
    print(case["model_id"], case["runtime"], case["status"])
```

This schedules six configurations per model: four device/dtype combinations plus
two auto-map/dtype combinations. Models without device-map support report
`UNSUPPORTED` for mapped jobs before allocating a model. Backend load/inference
errors retain their status and do not silently fall back to another dtype/device.
Each configuration owns a fresh worker and a distinct checkpoint directory; the
worker exits before the next configuration starts. `timeout` applies to each
configuration, including loading. Direct sweeps accept string load IDs/config paths or metadata mappings.
For a loaded detector, `loaded_model.benchmark(device=...)` explicitly reloads
temporary models from its effective metadata.

`load_options` maps model IDs to loading keywords. Per-model runtime values replace
the common axis, including list choices. For example, `{"device": "cpu",
"device_map": None, "dtype": "float32"}` pins one model to a CPU configuration
while others use the grid. Nested `model` values and `model_` prefixes are also
accepted; specifying one runtime key more than once is rejected. A non-null
`device_map` owns placement even if a device axis was supplied.

`seed` accepts an integer or a nonempty list/tuple of integers in `[0, 2**32-1]`.
Duplicate seeds are removed in order. Seeds combine with runtime choices: six
runtime configurations and two seeds schedule twelve runs per model. Each
aggregate case includes its scalar `seed`, with a separate result/checkpoint.
Owned worker processes apply the selected seed to loading and inference
(`seed_applied=True`). Borrowed live instances keep caller RNG
(`seed_applied=False`). Bitwise determinism across every backend is not promised.

```python
report = models.benchmark(
    ["ultralytics/yolov8n"],
    source="artifacts/benchmark_inputs/images_16",
    video_source="artifacts/benchmark_inputs/video_32f.mp4",
    device=["cpu", "cuda:0"], dtype=["float32", "float16"],
    seed=[42, 123], max_log_lines=30, log_interval=0.5,
    save="artifacts/benchmarks/seed-grid",
)
```

A seed list on `model.benchmark()` explicitly reloads temporary models even when
runtime arguments are omitted. With a scalar seed and no runtime choices, it
measures the current instance without reseeding or rewinding process RNG.

`allow_remote_code=True` explicitly permits the pinned Locate Anything
implementation; it still requires its dependency set and CUDA.

`kwargs` forwards instance arguments such as `iterations`, `warmup`, `prompt`, and
registered inference options. `source`, `video_source`, `modules`, and `seed` are
forwarded for compatibility. `preset=None` selects the legacy latency benchmark.
The level-3 application preset is not implemented.

## Representative benchmark (level 2)

```python
from klygo import models

if __name__ == "__main__":
    report = models.benchmark(
        ["ultralytics/yolov8n", "huggingface/grounding-dino-tiny"],
        preset="representative", source=None,  # Shared real COCO128 cache.
        device=["cpu"], dtype=["float32"], device_map=[None],
        batch=[1, 4], workers=[0, 1], prefetch=[0, 1],
        stream=[False, True], seed=[42, 123],
        iterations=3, warmup=5,
        save="artifacts/benchmarks/representative-001",
        max_log_lines=30, log_interval=0.5,
    )
```

Use `detector.benchmark(preset="representative", ...)` with the same controls to
measure a loaded instance. Without a runtime/seed grid it retains current weights.
Omitting `model_ids` on the multi-model API selects one model per supported library:
Ultralytics, Hugging Face, Torchvision, Detectron2, MMDetection, SuperGradients,
RF-DETR, PaddleDetection, TensorFlow SavedModel, KerasHub, KerasCV, Torch and Keras.
The explicit adapter table covers all 17 built-in wrapper families, including
Florence-2 and Locate Anything when selected by name. Missing dependencies and
unsupported hardware remain visible in outcomes.

`source=None` downloads [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/)
once to `artifacts/datasets/coco128`. All model jobs reuse that cache without
copying input images into their report folders. A custom `source` uses its full
provided size: pass a materialized labeled `Detections`, a flat YOLO dataset
directory, or a finite image source plus `target=Detections`/labeled directory.
Explicit targets must match source order and original image dimensions. Ground
truth must contain at least one object. Video and compatibility `modules` are
outside this preset.

Defaults are three full-dataset measurement repetitions, five warmup **batches**,
`batch=1`, `workers=1`, `prefetch=1`, both Native/Managed stream modes and all three
`paths=["raw", "native", "managed"]`. Counts and grids can be reduced for smoke
tests. Native and Managed use the full scheduling/stream matrix. Raw uses external
image batches and no base scheduling/stream controls. Native
batch/shape limits remain in effect; for example a dynamic TensorFlow signature
without a resize processor cannot stack differently sized images at batch > 1.
Such errors remain visible per case rather than changing the requested batch.
Explicit `prompt` is accepted. Otherwise Florence uses `<OD>`, Locate Anything
uses `person`, and Grounding DINO/YOLO-World use target class names. Accuracy still
covers **all** target classes; a restricted prompt or a VOC model on COCO is not
full COCO-class coverage.

Each configuration records:

- Raw: public `predict(raw=True)` on compatible decoded image batches. Only the
  base Media pipeline is bypassed; forward and its hooks remain active.
- Native: public `predict(native=True)` using the shared Media pipeline and
  returning original forward payloads per batch, including base streaming.
  Evaluation conversion is separate and leaves returned objects unchanged.
- Managed: public prediction through Klygo batching/scheduling/materialization or
  streaming, including standardized output construction.
- Completed batch latency normalized by actual batch size (mean, median, p95,
  p99, standard deviation), throughput, first-output latency, ready-output
  latency/throughput, and optional sampled RSS/CPU/native accelerator memory.
  Batch-normalized percentiles are not individual-image latency percentiles.
- A **separate profiling pass** with synchronized preprocessing, transfer, native
  call, native postprocessing and output conversion stages. Nested stage times
  are exclusive. Steps integrated into an upstream graph/predictor are marked
  `INTEGRATED_OR_NOT_APPLICABLE` with `None`, never fabricated zeroes.
- Precision, recall, AP50 and mAP over IoU .50:.95 from the first measured repeat;
  later repeats measure performance without changing the evaluation sample.

Raw/native call timing excludes evaluation-only conversion; ready timing adds it.
Managed throughput includes scheduling and output construction. Evaluation context
setup is outside Raw/Native call timers. Raw ready time includes conversion;
Native ready time also includes evaluation-context setup. Inputs are decoded before timing;
disk decoding, downloads and model loading are excluded. Aggregate jobs expose
`load_seconds` separately. Profiling and telemetry
have their own scope descriptions; unavailable telemetry is `None`. These scopes
must be considered before comparing numbers from different paths. Prediction
frames are retained for accuracy in every path, including streams; sampled memory
is not a steady-state streaming-memory benchmark.

Accuracy calls `metrics.evaluate()` on fresh, label-aligned copies, including
explicit VOC-to-COCO aliases. It uses Klygo's 101-point AP implementation, not the
official COCO crowd/ignore/maxDet evaluator. Existing native thresholds/NMS remain
configured as on the model; benchmark conversion introduces no extra filter.
Florence-2 and Locate Anything have no native confidence: their **evaluation
copies** receive equal score `1.0`, with
`confidence_policy="equal_score_1.0_evaluation_copy"` recorded. Tied-score AP is
order-sensitive and should not be interpreted as calibrated confidence ranking.

Custom subclasses reusing a built-in wrapper's native contract are supported.
An unrelated custom Detector supports public Raw directly through forward;
representative accuracy additionally needs a known evaluation-conversion contract.
A missing evaluation adapter is reported explicitly. `save_outputs=True` saves each
case's annotated image predictions and requires `save`; default False stores no
rendered media. Checkpoints, resume, runtime grids, seeds and bounded logging use
the same contracts as compatibility.

## Single-model API

```python
detector.benchmark(
    source=None, prompt=..., iterations=None, warmup=None, *,
    device=None, dtype=None, device_map=None, timeout=600, allow_remote_code=False, preset=None,
    video_source=None, modules=None, seed=42, save=None, resume=False,
    verbose=True, max_log_lines=25, log_interval=1, save_outputs=False,
    save_logs=True, log_timezone=None, log_color=False, cache=True, cache_dir=None, **kwargs,
)
```

When any runtime argument is supplied, or seed is a list, the instance API snapshots
its effective metadata and remembered prompt, then delegates to the same
`models.benchmark()` orchestrator. It returns an aggregate report with one case
per runtime configuration. No duplicate inference engine is involved.

```python
model = models.load("ultralytics/yolov8n", device="cpu", dtype="float32")
report = model.benchmark(
    source="artifacts/benchmark_inputs/images_16",
    video_source="artifacts/benchmark_inputs/video_32f.mp4",
    preset="compatibility",
    device=["cpu", "cuda:0"],
    dtype=["float32", "float16"],
    device_map=[None],
    save="artifacts/benchmarks/instance-grid",
)
```

Temporary models reload the class/checkpoint declared by effective metadata;
unsaved native weight edits are not copied. The original model, parameters,
prompt and prediction settings remain unchanged and usable. The original stays
resident while temporary workers run, so its memory is additional to each worker.
A reloadable wrapper must live in an importable module; interactive/local classes
and bare in-memory `Detector` modules cannot use this path. `timeout` applies per
temporary configuration. `allow_remote_code=True` opts into remote code on reload.
Neither control changes ordinary measurement of an existing instance.

Omitting runtime arguments and using a scalar seed retains the existing behavior below:

With `preset=None`, omitted counts resolve to 20 measured iterations and five
warmups. Existing positional calls remain supported. The method resolves images
before timing and returns `latency_avg_ms`, `latency_median_ms`, `latency_p95_ms`,
`fps`, `images_per_iteration`, `measurement_scope`, and effective configuration.
Latency is per complete iteration, not per image. The existing native runtime selects Torch, Keras-Torch, Keras-TensorFlow,
TensorFlow or Paddle synchronization around timing. This API does not accept stream, scheduling, or sampling controls.

With `preset="compatibility"`, omitted counts resolve to one execution and zero
warmups. Other counts are rejected. The supplied finite source must contain 16
real images, and `video_source` must be a real video decoding to exactly 32 frames.
Both inputs are required, including for focused module selections. The library
never generates synthetic benchmark inputs. Test fixtures may use generated media.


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
| True | True | False | Original forward payload per prepared batch |
| True | True | True | Expected ValueError |

Native uses the same base streaming pipeline for every backend. A separate Raw
case checks exact-source forward execution on compatible in-memory images.
Raw rejects base streaming/packing. Backend-specific lazy payloads are fully
consumed for benchmark timing.

In owned worker processes the suite scopes Python, NumPy and available Torch RNG state and prediction
configuration. This is not a promise of bitwise determinism for every backend.
It does not change model dtype, compare accuracy, or perform a precision sweep.

## Optional visual outputs

Input images and video are never copied into the report directory. Source-type
cases reuse an original image directory where possible. In-memory inputs are
staged only for the `sources` module in a temporary directory, removed on success,
failure or interruption. Other modules do not write input images at all. Video
is always read from its supplied source.

Set `save_outputs=True` on either API to keep annotated inference results from
`outputs/images_16` and `outputs/video_32`. For compatibility this requires `preset="compatibility"`,
a `save` directory, and the `outputs` module selected (or `modules=None`). It
uses `Detections.save_images()` and `save_video()` on the actual predictions;
video validation and rendering consume the stream once at the input frame rate.

```python
report = models.benchmark(
    ["ultralytics/yolov8n"],
    source="artifacts/benchmark_inputs/images_16",
    video_source="artifacts/benchmark_inputs/video_32f.mp4",
    modules=["outputs"], save_outputs=True,
    save="artifacts/benchmarks/visual-results",
)
```

Each configuration's output folder contains `outputs/images/*.png` (16 annotated
images) and `outputs/video.mp4` (32 annotated frames). Their case details include
an `artifact` path relative to that configuration's report directory. Default
`save_outputs=False` retains only structured reports and completion timestamps.
Successful exports are reused on resume. Changing `save_outputs` changes the run
manifest and requires a new save directory.

## Returns and persistence

Both suite APIs return dictionaries with `schema_version`, `manifest`, `cases`,
`counts`, `complete`, and `passed`. The multi-model report also returns `coverage`: `candidates` counts models,
`runs` counts configurations, and `passed` counts passing configurations. Each
aggregate case includes `model_id` and requested `runtime`; `id` also distinguishes
configurations when a model has more than one run.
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
Successful aggregate configuration jobs are reused without loading them again.
Changing runtime axes or seeds requires a new run directory; failed configurations retry
independently when resuming the same grid. A new
configuration or changed input requires a new run directory. Display settings
may change on resume without invalidating measurement checkpoints. Use one writer per
directory; do not run simultaneous resume jobs into the same directory.

`max_log_lines=25` controls retained log history and requires a positive integer.
`save_logs=True` writes timestamped progress lines to `benchmark.log` inside `save`.
`log_timezone=None` uses the local system timezone (or pass an integer/float UTC offset like `7` or a `tzinfo`), `save_logs=True` writes `benchmark.log` whenever `save` is set, `log_color=False` (set `True` to enable) controls ANSI colorized status tags in interactive notebook and TTY output (file logs remain plain text), and `cache=True` / `cache_dir=None` controls automatic download and caching of default compatibility inputs into a flat UUIDv4 folder under `cache_dir` or `"."`. Passing `cache_dir` with `cache=False` or alongside both custom `source` and `video_source` raises `ValueError`.
`log_interval=1` controls refresh time in seconds and requires a finite positive
number. Both APIs accept these settings. Progress refreshes one Colab/IPython
display at that interval and retains at most the configured number of lines. Terminals update a single rolling line. Direct latency measurements also show
bounded progress. Initial/final updates are immediate; periodic updates use the
selected interval. Loading and case
start/status events arrive from workers before their final result, and the elapsed
status updates as new events arrive during long cases. `verbose=False` disables display updates.
Python backend output enters the same bounded window. Disposable workers suppress
native file-descriptor output; native output from caller-owned models may bypass
Python capture. Set `save_logs=True` to retain plain timestamped `benchmark.log`; otherwise
console history is not saved. `completion.log` contains one UTC completion
timestamp and marker after a run finishes. JSON checkpoints and summaries retain structured case outcomes.

Persist the run directory to durable storage to survive a complete Colab runtime
loss; automatic Drive mounting or cloud upload is not provided.

## Supplied-media example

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
single = detector.benchmark(
    "artifacts/benchmark_inputs/images_16", video_source="artifacts/benchmark_inputs/video_32f.mp4",
    preset="compatibility", modules=["modes"],
)
print(single["counts"])
```

For installed real backends, run this from a guarded script or Colab:

```python
from klygo import models

if __name__ == "__main__":
    report = models.benchmark(
        ["ultralytics/yolov8n", "huggingface/grounding-dino-tiny"],
        source="artifacts/benchmark_inputs/images_16",
        video_source="artifacts/benchmark_inputs/video_32f.mp4",
        load_options={"ultralytics/yolov8n": {"device": "cuda:0"},
                      "huggingface/grounding-dino-tiny": {"device": "cuda:0"}},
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

## Vocabulary and native stream coverage

Compatibility preserves all eight native/stream/packed combinations, including
expected rejection types/messages. When a wrapper registers native backend
streaming (such as Ultralytics `model_stream=True`), `modes/n1s1p0` and
`modes/n1s1p1` substitute `model_stream=True` for `stream=True` so `modes/n1s1p0`
consumes the native iterator once and verifies its per-image result count; other
wrappers verify the expected native-mode stream rejection. Managed outputs validate
frame order, unique UIDs, geometry, class IDs against active frame names, empty input,
and packed parity.

`prompts/vocabulary_transitions` checks default, custom, omitted, same, different
and None prompts. Required-prompt wrappers validate their documented reset error.
Previously returned names and fixed model vocabulary must remain unchanged. Native
set_classes calls are counted separately for each transition when available;
benchmark restores the original native vocabulary and remembered configuration.

Logs use plain aligned columns with the existing bracketed `[HH:MM:SS]` timestamp
precision. Model jobs retain their `[i/N]` counters. Colab refreshes one bounded
plain-text log window; terminals use a simple status line, with status colors on
TTY outputs. Non-TTY consoles print throttled plain lines. There is no HTML
dashboard or progress bar. Duplicate renders are suppressed. `save_logs=True`
retains timestamped benchmark.log with ANSI colors stripped; verbose=False can
still save file logs. completion.log retains its existing completion-only role.

## Instance ownership

One active inference session per detector instance. Each inference thread owns
its instances; finish or close streams before reusing an instance. See the
[concurrency contract](../thread-safety.md) for native limitations, shared resources,
benchmark seed behavior and validation status.

For in-process runs on borrowed instances, prediction state is scoped but global
RNG is neither reseeded nor rewound. Consult `seed_applied` and `seed_scope`.
