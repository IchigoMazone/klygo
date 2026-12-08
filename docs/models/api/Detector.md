# `models.Detector`

```python
models.Detector(
    metadata: Optional[Dict[str, Any]] = None,
    backend: Optional[str] = None,
    model_id: Optional[str] = None,
    **kwargs,
) -> None
```

Base Layer-2 object-detection engine providing unified batch/streaming inference, coordinate restoration, benchmarking, configuration export, and multi-backend hardware dispatch.

## Contract

`Detector` subclasses [`models.BaseModel`](BaseModel.md) and sets `task="Object-Detection"`. Every detector implements `forward(images, prompt=None, native=False)`. Before that method runs, `predict()` resolves priority arguments and `<group>_` prefixes into the active `self.metadata` groups. A wrapper reads those groups explicitly, performs preprocessing, calls its native model, formats the result, and passes it to `outputs.build_detections()`.

1. **Persistent Prediction Configuration & Public Properties**:
   - `self.metadata["model"]`: Stores requested `device`, `dtype` and, where supported, `device_map`. Defaults are `None`, preserving native model defaults. Wrappers read this group directly; native model changes do not rewrite it.
   - `self.names`: Complete fixed native vocabulary for closed models; `{}` for open/generated models. This mapping does not change during prediction. Managed result names contain only detected classes, retaining their IDs; generated labels are local to one predict invocation. See the [vocabulary contract](../execution/README.md#prompt-and-vocabulary-contract).
   - `self.predict_config`: Independent, defensive `deepcopy` snapshot of effective inference options (such as `prompt`, `threshold`, `iou`). External mutation of the returned dictionary does not mutate model state.
   - Persistent settings: `predict()` automatically retains configured `prompt`, `threshold`, and `iou` across successive calls. Passing `prompt=None` clears the remembered prompt and restores default vocabulary for models that support it; models requiring a text prompt reject None. Execution controls (`batch`, `workers`, `prefetch`, `vid_stride`, `max_frames`, `stream`, `native`, `packed`, `verbose`) are never persisted.
2. **Native Wrappers and Hooks**:
   - Concrete wrappers own preprocessing, input placement and native model calls; reuse the input/transform/output hooks from detection/hooks.py.
   - Built-in wrappers implement their framework-specific helpers directly. A new custom model can perform native preprocessing and inference inside `forward` and return frames from [`outputs.build_detections`](../../outputs/api/build_detections.md), through an output hook.
   - `_prediction_session(options)` is an optional private context-manager hook yielding an inference callable. It runs once for a managed prediction and closes when its stream ends, fails or is explicitly closed. The default yields `forward`; native libraries own predictor reuse.
   - Native APIs own device placement, precision and input alignment; benchmark synchronization uses native framework barriers. The [execution guide](../execution/README.md) explains the compatibility boundary.
3. **Inference Engine (`predict`)**:
   - Resolves single images, lists of images, directories, or video streams through `klygo.media`.
   - Applies call-local parameter overrides (`**kwargs`) validated against `metadata.flags` and `metadata.priority`.
   - Automatically restores bounding-box coordinates to original image dimensions when inputs carry a `klygo.preprocessing` transformation trace.
   - Supports `stream=True` to return the same `klygo.models.detection.results.Detections` type in lazy one-pass mode, processing long videos in bounded memory. When `media.load(..., stream=True)` already created a stream, `predict(source)` detects `source.is_stream` automatically; callers declare streaming only once. Use materialized media when random access is required.
   - Uses one decode worker and one prefetched batch by default. Preparation of upcoming batches overlaps inference; `prefetch` bounds the batches ahead of the current batch. Higher `workers` values decode independent images and preprocess decoded video frames concurrently; `workers=0` or `prefetch=0` disables background decoding. Video reads stay in source order, preventing worker scheduling from causing backward seeks on a shared reader. For plain OpenCV video sources, the default Ultralytics single-worker path prepares a whole batch on its source producer without a separate decode executor or per-frame Futures. Image inputs and sources with collection-level transforms or filters retain separate source and decode preparation so those stages can overlap. Known single-batch inputs with default workers avoid thread-pool startup. RGB image normalization keeps an independent copy without a second RGB conversion. Temporary decoded video pixels are not retained by output frames.
   - Managed Ultralytics inputs use contiguous BGR arrays, including PIL inputs and lazily transformed images, so compatible initialized predictors can reuse the prepared-input path. Native array outputs remain arrays during result packing; output ownership, validation, precision, coordinate restoration, and public signatures are unchanged.
   - `native=True` shares Managed's Media, batching, workers, prefetch and streaming. One batch returns its unchanged forward payload, multiple batches return a list; streaming yields one payload per batch.
   - `raw=True` passes the exact source to `forward(native=True)` without base preparation. Existing forward hooks still run. It rejects base streaming, packing and non-default batch/sampling/scheduling controls. See [input contracts and migration](../inference-modes.md).
   - `packed=True` returns materialized `Detections` using shared compact arrays and lazy frame facades. It cannot be combined with `stream=True`.
4. **Lifecycle & Isolated Benchmarking**:
   - `warmup()`: Run a single 640Ã—640 dummy inference pass to initialize GPU kernels.
   - `benchmark(source=None, iterations=20, warmup=5, **kwargs)`: Measure completed prepared-input latency (ms) and throughput (FPS) with native accelerator synchronization. Temporary overrides apply only during the benchmark run and are safely restored on completion or failure.

## Parameters

- `metadata`: `Dict[str, Any] | None`, default `None` â€” model metadata mapping or `Box`.
- `backend`: `str | None`, default `None` â€” runtime backend name (`"Ultralytics"`, `"Hugging Face"`, `"Torchvision"`, `"Keras"`, `"PyTorch"`).
- `model_id`: `str | None`, default `None` â€” model identifier or weight path.
- `**kwargs`: `Any` â€” forwarded to `BaseModel.__init__`.

## Key Methods and Properties

- `metadata["model"]`: Requested runtime configuration. Inspect `detector.model` through its native framework to obtain current device and dtype.
- `predict_config`: Read-only defensive snapshot dictionary of remembered inference parameters.
- `predict(source, prompt=None, batch=1, workers=1, prefetch=1, vid_stride=1, max_frames=None, stream=False, native=False, packed=False, verbose=True, **kwargs) -> Detections`: Run Klygo-managed or supported backend-native detection.
- `forward(images, prompt=None, native=False) -> Any`: Subclasses return original model output when `native=True`, or managed `Detection` frames otherwise.
- `benchmark(source=None, iterations=20, warmup=5, **kwargs) -> dict[str, Any]`: Measure latency and FPS in isolation without mutating persistent model settings.
- `warmup() -> None`: Warm up the accelerator pipeline on a 640Ã—640 image.
- `export(output_path="config.json", overwrite=False) -> pathlib.Path`: Export the resolved registry configuration directly to a JSON file.
- `help() -> None`: Display a Rich guide covering parameters and usage.

## Model lifetime

Create a new detector to start with fresh prediction settings. Release references to the detector and any active prediction streams when finished. Use the underlying framework to manage device placement.

## Native model persistence

Use the framework API on `detector.model` to save a loaded model.

| Backend | Native save call |
| --- | --- |
| Ultralytics | `detector.model.save("model.pt")` |
| Torchvision / PyTorch | `torch.save(detector.model.state_dict(), "model.pt")` |
| Hugging Face | `detector.model.save_pretrained("checkpoint")` |
| Keras / KerasHub | `detector.model.save("model.keras")` or `detector.model.save_to_preset("preset")` where supported |

For Hugging Face, save the processor and tokenizer with their own `save_pretrained()` methods when present and needed for reload.

`detector.export("detector.json")` separately writes Klygo's resolved configuration. It includes the wrapper class, model identifier, parameter groups, and overrides loaded from `models.json`. It does not export native weights.

## Returns

Returns a `Detector` wrapper instance in `"READY"` state.

## Errors and edge cases

- Calling `forward()` on the base `Detector` without overriding it or attaching a callable `self.model` returns empty detections.
- Passing an undeclared or locked parameter to `predict(**kwargs)` raises `ValueError`.

## Example

See [`Detector.py`](../../../examples/models/Detector.py) for a standalone executable script.

## Tests

See [`test_preprocessed_input.py`](../../../test/models/test_preprocessed_input.py) and [`test_torchvision_backend.py`](../../../test/models/test_torchvision_backend.py).

Declare streaming at either input boundary, never both:

```python
source = media.load("video.mp4", stream=True)
results = detector.predict(source)

# Equivalent when passing a path directly:
results = detector.predict("video.mp4", stream=True)

# Override or disable the YOLO-style decode read-ahead:
results = detector.predict(source, batch=8, workers=2, prefetch=2)
results = detector.predict(source, workers=0)

# Shared Media pipeline; yield original backend payloads per batch.
results = detector.predict(
    "video.mp4",
    native=True,
    stream=True,
    batch=8,
    threshold=0.35,
    iou=0.5,
)

# Compact materialized annotations for large finite sources.
results = detector.predict("images/", packed=True)
```

## Complete executable example

```python
"""Executable example for klygo.models.Detector."""

from PIL import Image
from klygo import models
from klygo.models.detection import results as outputs


class ToyDetector(models.Detector):
    def __init__(self, metadata=None, **kwargs):
        super().__init__(metadata=metadata, backend="PyTorch", **kwargs)
        self.names = {0: "person", 1: "car"}

    def forward(self, images, prompt=None, native=False):
        threshold = float(self.metadata.get("post", {}).get("threshold", 0.25))
        raw = [
            {
                "boxes": [[10.0, 15.0, 90.0, 110.0]],
                "scores": [0.92 if threshold <= 0.92 else 0.0],
                "labels": ["person"],
                "class_ids": [0],
            }
            for _ in images
        ]
        if native:
            return raw
        return outputs.build_detections(images, raw, names=self.names)


schema = models.configure(
    "toy-detector",
    flags=models.flags(model=False, post=True),
    priority=models.priority(models.flags(model=False, post=True), post=("threshold",)),
    implementation=ToyDetector,
    threshold=0.3,
)

detector = models.load(schema)
sample = Image.new("RGB", (128, 128), color=(30, 60, 90))
detections = detector.predict(sample, threshold=0.5)
print(detector.task, len(detections), len(detections[0].boxes))
```

## Benchmark runtime configuration

Configure `device`, `dtype` and supported `device_map` in `models.load()`. The
benchmark uses the existing native model; runtime requests are not temporary
inference overrides. `load_options` in the report contains a defensive copy of
those requested values, including `None`. It does not claim to report current
parameter placement or precision after native changes.

```python
from klygo import models

model = models.load("keras/tiny-yolov2-voc", device="cpu", dtype="float32")
report = model.benchmark("image.jpg", iterations=20, warmup=5)
print(report["load_options"], report["latency_avg_ms"], report["fps"])
```

Set `KERAS_BACKEND=torch` or `KERAS_BACKEND=tensorflow` before importing Keras
for this example. Each timed
iteration waits for native work before starting the clock and before stopping
it. TensorFlow uses `tf.test.experimental.sync_devices`; Paddle uses its native
device barrier. Torch synchronization covers visible CUDA devices so a sharded
Hugging Face model is not timed using only the default device. Run without
concurrent accelerator work in this process. Media resolution and warmup are
excluded; input preparation, inference, conversion and packing are included.

`runtime_backend` is selected from the actual native model type, not metadata:
`torch`, `keras-torch`, `keras-tensorflow`, `tensorflow`, `paddle`, or `custom`.
RF-DETR inference facades are inspected through their owned model. Only the
selected runtime is synchronized, even if other frameworks are imported.
`custom` uses a synchronous barrier-free path; custom asynchronous engines must
provide their own benchmark implementation.

### Modular compatibility checks

`benchmark(preset="compatibility", source=images, video_source=video, modules=None,
seed=42, save=None, resume=False, verbose=True)` requires 16 supplied real images
and exactly 32 decoded video frames. It preserves the caller's prediction settings
and uses the existing load-time runtime configuration. For the complete module
list, checkpoint/resume contract and bounded live logging, see
[benchmark](benchmark.md).

### Runtime combinations from an instance

`detector.benchmark(device=["cpu", "cuda:0"], dtype=["float32", "float16"],
device_map=[None], ...)` delegates to the same runtime orchestrator and returns
an aggregate report. Every configuration reloads a temporary model from effective
metadata in a fresh worker. Remembered prompts/settings carry over; the original
model and weights remain resident and unchanged. Unsaved native weight edits are
not copied into temporary models. Omit runtime arguments to measure the existing
instance. See [benchmark runtime combinations](benchmark.md) for details.

### Seeds and live display

`benchmark(seed=[42, 123], max_log_lines=30, log_interval=0.5, ...)` supports
multiple seed runs through temporary workers and the shared orchestrator. A
scalar seed without runtime choices keeps the caller RNG while measuring the
current model (`seed_applied=False`). Log history is bounded by `max_log_lines`; periodic display
updates use `log_interval` seconds, with immediate initial/final updates.

### Optional rendered results

`save_outputs=False` retains no input media. Set `save_outputs=True` with a save
directory and compatibility `outputs` cases to keep annotated images and video.
File-source tests reuse existing directories or disposable staging. See
[benchmark](benchmark.md#optional-visual-outputs) for the output layout.

### Representative benchmark

`benchmark(preset="representative", source=None, target=None, batch=1,
workers=1, prefetch=1, stream=[False, True], paths=None, iterations=3, warmup=5)`
measures raw/native/managed execution, separate stage timing, resources and mAP.
The displayed counts are resolved preset defaults. Omission of source uses the
shared real COCO128 cache. A supplied image source requires aligned ground truth;
labeled collections/directories supply their own targets. Runtime and seed grids
are supported. See [level-2 scope and accuracy policy](benchmark.md#representative-benchmark-level-2).

## Instance ownership

One active inference session per detector instance. Each inference thread owns
its instances; finish or close streams before reusing an instance. See the
[concurrency contract](../thread-safety.md) for native limitations, shared resources,
benchmark seed behavior and validation status.
