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

`Detector` subclasses [`models.BaseModel`](BaseModel.md) and sets `task="Object-Detection"`. Every detector implements `forward(images, prompt=None)`. Before that method runs, `predict()` resolves priority arguments and `<group>_` prefixes into the active `self.metadata` groups. A wrapper reads those groups explicitly, performs preprocessing, calls its native model, formats the result, and passes it to `outputs.build_detections()`. `run_inference()` remains an optional adapter for framework-specific execution, not a required wrapper pattern.

1. **Persistent Prediction Configuration & Public Properties**:
   - `self.device`: Read the current model device, with metadata as a fallback.
   - `self.dtype`: Read the current model dtype, with metadata as a fallback.
   - `self.original_names`: Full vocabulary for fixed-vocabulary models. `self.names` contains the selected prompt vocabulary with original class IDs; result-only labels never update it. Prompt hooks own normalization and vocabulary selection through `prepare()`.
   - `self.predict_config`: Independent, defensive `deepcopy` snapshot of effective inference options (such as `prompt`, `threshold`, `iou`). External mutation of the returned dictionary does not mutate model state.
   - Persistent settings: `predict()` automatically retains configured `prompt`, `threshold`, and `iou` across successive calls. Passing `prompt=None` clears the remembered prompt and restores default vocabulary for models that support it; models requiring a text prompt reject None. Execution controls (`batch`, `workers`, `prefetch`, `vid_stride`, `max_frames`, `stream`, `native`, `packed`, `verbose`) are never persisted.
2. **Optional Execution Helpers and Native Wrappers**:
   - `self.cast_inputs(inputs)`, `self.run_inference(inputs, **model_kwargs)`, `self.get_output_device(outputs)`, `self.sync_device(tensor, target_device)` and `self.format_results(raw_outputs)` remain compatible for existing custom models.
   - Built-in wrappers implement their framework-specific helpers directly. A new custom model can perform native preprocessing and inference inside `forward` and return frames from [`outputs.build_detections`](../../outputs/api/build_detections.md), without calling any execution dispatcher.
   - `_prediction_session(options)` is an optional private context-manager hook yielding an inference callable. It runs once for a managed prediction and closes when its stream ends, fails or is explicitly closed. The default yields `forward`; YOLO prepares predictor reuse in its own session.
   - Device, dtype, cache management and benchmark synchronization use lazy shared runtime helpers. The [execution guide](../execution/README.md) explains the compatibility boundary.
3. **Inference Engine (`predict`)**:
   - Resolves single images, lists of images, directories, or video streams through `klygo.media`.
   - Applies call-local parameter overrides (`**kwargs`) validated against `metadata.flags` and `metadata.priority`.
   - Automatically restores bounding-box coordinates to original image dimensions when inputs carry a `klygo.preprocessing` transformation trace.
   - Supports `stream=True` to return the same `klygo.models.detection.results.Detections` type in lazy one-pass mode, processing long videos in bounded memory. When `media.load(..., stream=True)` already created a stream, `predict(source)` detects `source.is_stream` automatically; callers declare streaming only once. Use materialized media when random access is required.
   - Uses one decode worker and one prefetched batch by default. Preparation of upcoming batches overlaps inference; `prefetch` bounds the batches ahead of the current batch. Higher `workers` values decode independent images and preprocess decoded video frames concurrently; `workers=0` or `prefetch=0` disables background decoding. Video reads stay in source order, preventing worker scheduling from causing backward seeks on a shared reader. For plain OpenCV video sources, the default Ultralytics single-worker path prepares a whole batch on its source producer without a separate decode executor or per-frame Futures. Image inputs and sources with collection-level transforms or filters retain separate source and decode preparation so those stages can overlap. Known single-batch inputs with default workers avoid thread-pool startup. RGB image normalization keeps an independent copy without a second RGB conversion. Temporary decoded video pixels are not retained by output frames.
   - Managed Ultralytics inputs use contiguous BGR arrays, including PIL inputs and lazily transformed images, so compatible initialized predictors can reuse the prepared-input path. Native array outputs remain arrays during result packing; output ownership, validation, precision, coordinate restoration, and public signatures are unchanged.
   - `native=True` bypasses Klygo media decoding and returns the original native model output without conversion to `Detections`. Ultralytics may own source decoding; backends without a source loader accept in-memory images directly. `prompt` and registered inference parameters keep their normal public names, such as `threshold` and `iou`. Pipeline controls `stream`, `batch`, `workers`, `prefetch`, `vid_stride`, and `max_frames` are unavailable in native mode. Backend-specific controls use their registered prefix, for example `model_stream=True`.
   - `packed=True` returns materialized `Detections` using shared compact arrays and lazy frame facades. It cannot be combined with `stream=True`.
4. **Lifecycle & Isolated Benchmarking**:
   - `warmup()`: Run a single 640×640 dummy inference pass to initialize GPU kernels.
   - `benchmark(source=None, iterations=None, warmup=None, *, preset=None, ...)`: Defaults to 20 prepared-input measurements and five warmups; synchronizes loaded Torch CUDA devices around timing. `preset="compatibility"` selects modular API checks, checkpoint/resume and rotating logs. Temporary overrides are restored on completion or failure. See the [benchmark reference](benchmark.md).

## Parameters

- `metadata`: `Dict[str, Any] | None`, default `None` — model metadata mapping or `Box`.
- `backend`: `str | None`, default `None` — runtime backend name (`"Ultralytics"`, `"Hugging Face"`, `"Torchvision"`, `"Keras"`, `"PyTorch"`).
- `model_id`: `str | None`, default `None` — model identifier or weight path.
- `**kwargs`: `Any` — forwarded to `BaseModel.__init__`.

## Key Methods and Properties

- `device`: Read-only current model device string. For a model spread over multiple devices, reports the first parameter's device.
- `dtype`: Read-only current model dtype string. For mixed precision models, reports the first parameter's dtype.
- `predict_config`: Read-only defensive snapshot dictionary of remembered inference parameters.
- `predict(source, prompt=None, batch=1, workers=1, prefetch=1, vid_stride=1, max_frames=None, stream=False, native=False, packed=False, verbose=True, **kwargs) -> Detections`: Run Klygo-managed or supported backend-native detection.
- `forward(images, prompt=None, native=False) -> Any`: Subclasses return original model output when `native=True`, or managed `Detection` frames otherwise.
- `benchmark(source=None, prompt=..., iterations=None, warmup=None, *, preset=None, video_source=None, modules=None, seed=42, save=None, resume=False, verbose=True, **kwargs) -> dict[str, Any]`: Measure latency or run compatibility checks without mutating persistent model settings.
- `warmup() -> None`: Warm up the accelerator pipeline on a 640×640 image.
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

# Ultralytics owns decoding while Klygo still returns Detections.
results = detector.predict(
    "video.mp4",
    native=True,
    model_stream=True,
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

    def forward(self, images, prompt=None):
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
