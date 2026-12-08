# Raw, Native and Managed inference

All three modes use the same detector instance, forward method, weights and load
configuration. Only `raw` is new in the public predict signature, after `packed`.

| Behavior | Raw | Native | Managed |
|---|---|---|---|
| Exact original source reaches forward | Yes | Prepared image batches | Prepared image batches |
| Media resolution and materialization | Bypassed at base layer | Shared pipeline | Shared pipeline |
| Existing forward input/prompt/output hooks | Active | Active | Active |
| Forward native flag | True | True | False/default |
| Base batch/workers/prefetch/sampling | Unavailable | Supported | Supported |
| Base stream | Unavailable | Payload per batch | Detection per image |
| Output conversion/packing at base layer | None | None | Detections |
| Packed | Unavailable | Unavailable | Non-stream only |

## Usage and payload containers

```python
from PIL import Image
from klygo import models

model = models.load("torch/tiny-yolov2-voc")
images = [Image.open("street.jpg").convert("RGB")]
raw = model.predict(images, raw=True)  # images itself reaches forward.
native = model.predict("street.jpg", native=True)
managed = model.predict("street.jpg")

stream = model.predict("video.mp4", native=True, stream=True, batch=4)
try:
    for payload in stream:
        pass  # One untouched forward result per prepared batch.
finally:
    stream.close()
```

Native with zero prepared batches returns an empty list; one batch returns the
exact forward payload; two or more batches return a list containing those exact
payloads in order. A payload may itself be a list, dict, tensor or generator.
The base layer does not flatten it, impose an image-count constraint on it, or
consume a generator to normalize it. Streaming always yields one original payload
per batch, including the last partial batch. Backend payload generators retain
their own lifecycle; close them when abandoning their execution.

Managed retains per-image result validation, names, frame indices, provenance,
coordinate restoration and timing metadata. Raw and Native do not gain those
Detection-specific guarantees.

Raw rejects native=True, packed=True, stream=True and non-default batch, workers,
prefetch, vid_stride or max_frames. Native rejects packed=True. Any mode rejects
stream=True together with packed=True. Existing type and range checks still apply.
Raw verbosity is passed to a forward/session callable that accepts it; there is
no base progress bar. Backend options retain existing priority/prefix routing.
Execution flags are never persisted as inference configuration.

## Migration from the previous Native definition

Old Native bypassed Media and could delegate file loading to Ultralytics. Use
`raw=True` for that input path. `native=True` now resolves paths/videos/MediaFrames
through the same pipeline as Managed and supports base batching and streaming.
The compatibility `predict_native` method delegates to Raw. Custom detectors must
implement forward; overriding predict_native alone does not implement Raw/Native.

Raw means bypassing the base data pipeline, not calling a backend directly.
Forward hooks still preprocess, transfer, prompt and postprocess as designed by
the concrete wrapper. It is not a zero-overhead backend call.

## Input contracts and verification

A list of RGB PIL images is the common forward fixture for built-in wrappers.
This is not a promise that all wrappers accept tensors, dicts, paths or a single
image in Raw mode. Native/Managed resolve supported media sources first.

| Wrapper families | Raw fixture and additional constraints |
|---|---|
| Torch Tiny YOLOv2, Torchvision | RGB PIL image list; configured torchvision processor remains active |
| Keras Tiny YOLOv2, KerasHub D-FINE/RetinaNet, KerasCV YOLOv8 | RGB PIL image list; native converter/shape grouping remains active |
| TensorFlow SavedModel | RGB PIL image list; native signature and configured resizing constrain batch shape |
| Detectron2, MMDetection | RGB PIL image list; configured native transforms remain active |
| PaddleDetection | RGB PIL image list; TestReader transforms remain active |
| SuperGradients, RF-DETR | RGB PIL image list; upstream predict controls its accepted additional types |
| Ultralytics YOLO/YOLO-World | RGB PIL image list or a native source accepted by upstream predict; World needs a vocabulary |
| HF DETR | RGB PIL image list; processor and native object postprocessing remain active |
| HF Grounding DINO | RGB PIL image list plus class prompt; native payload is unchanged by this refactor |
| HF Florence-2 | RGB PIL image list plus task prompt; native generation payload is unchanged |
| HF Locate Anything | RGB PIL image list plus label prompt; original per-image/query generation remains active |

The exact source object is not validated or wrapped by Raw. Forward and its hooks
report unsupported inputs themselves. See [benchmark scopes](api/benchmark.md)
for measured comparisons; timings include the stated scope, not an assumed exact
pipeline-overhead subtraction. MediaFrames supplied by callers retain their
indexed choice; media.load defaults remain unchanged.

## Native payload boundaries

Raw and Native both request the existing forward native branch. That branch is
backend-specific and is unchanged by this refactor:

| Family | Forward native payload |
|---|---|
| Torch/Keras Tiny YOLOv2 | Dense decoded box/class-score tensor |
| Torchvision | Original list of prediction dictionaries |
| Ultralytics YOLO/World | Original Results list or upstream generator |
| HF DETR | Original processor.post_process_object_detection result |
| HF Grounding DINO | Original model output before grounded postprocessing |
| HF Florence-2 | Original generation tensor/GenerateOutput |
| HF Locate Anything | Original nested per-image/per-query generation responses |
| KerasHub/KerasCV | Original Keras forward payload, with existing geometry grouping |
| TensorFlow SavedModel | Original signature output mapping |
| Detectron2 | Original prediction dictionaries containing Instances |
| MMDetection | Original DetDataSample list |
| PaddleDetection | Original model output mapping |
| SuperGradients | Original images prediction container |
| RF-DETR | Original supervision predictions; upstream controls scalar/list shape |

Some native branches return before decoding/postprocessing that Managed performs.
Native-to-Managed timing differences can include those backend operations as well
as Klygo normalization/packing. They are not an exact packing-overhead estimate.
Stage profiling covers actual forward calls; evaluation-only conversion is
excluded from stage samples and reported separately in ready timing. Load device,
dtype and device_map remain recorded as requests; None means an upstream default,
not an inferred CPU/float32 setting. Native runtime detection and memory samples
are separate from those requested settings.

## Indexed measurement and selected default

The existing path resolver keeps indexed=True; media.load still defaults to
indexed=False and caller-owned MediaFrames retain their choice. A local CPU
probe used the existing 16 real images and 32-frame real video, both modes,
batch 1/4, workers 0/2 and prefetch 0/2. Each of 64 cells had one warmup and three
measured repeats, with randomized cell order (seed 42). The model returned empty
outputs to isolate the base pipeline; these are not detector throughput results.

| Source / indexed | Init ms | First result / total ms | FPS | Peak RSS MiB | Three repeated accesses ms |
|---|---:|---:|---:|---:|---:|
| 16 images / False | 10.30 | 85.29 | 187.65 | 95.50 | 13.20 |
| 16 images / True | 5.08 | 92.59 | 172.81 | 92.96 | 14.04 |
| 32 video frames / False | 15.60 | 41.44 | 785.44 | 90.74 | 1.93 |
| 32 video frames / True | 4.61 | 42.17 | 759.56 | 91.65 | 2.26 |

Values are medians of cell medians. Initialization is included in total/FPS;
non-stream first delivery occurs when predict returns. RSS is a sampled absolute
process value, not zero-allocation or asymptotic-memory evidence. Indexed improved
initialization here, while total time and repeat access did not show a universal
win. This small workload does not justify changing the existing resolver default.
Index metadata still grows with item count. Raw does not use it; stream paths
consume their source iterators rather than selecting an indexed loader.

See the [validation report](inference-validation.md) for tested configurations and limits.

## Instance ownership

One active inference session per detector instance. Each inference thread owns
its instances; finish or close streams before reusing an instance. See the
[concurrency contract](thread-safety.md) for native limitations, shared resources,
benchmark seed behavior and validation status.
