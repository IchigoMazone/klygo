# `klygo.models` Documentation

`klygo.models` provides a unified, multi-backend AI model orchestration layer for configuring metadata schemas, resolving local or registry models, managing hardware lifecycles, and executing standardized object-detection inference across Ultralytics, Hugging Face, Torchvision, KerasHub/KerasCV, Detectron2, MMDetection, TensorFlow and PaddleDetection, with native PyTorch/Keras architectures.

Performance comparisons must follow the execution-path, fairness, parity, latency,
throughput, and stability requirements in
[`BENCHMARK_CRITERIA.md`](BENCHMARK_CRITERIA.md).

Interactive Google Colab Tutorial:
[Open in Colab](https://colab.research.google.com/github/IchigoMazone/klygo/blob/v2-release/tutorials/models/Document_Models_Overview.ipynb)

Local Tutorial Notebooks (`tutorials/models/`, 1-to-1 with `klygo/models/` submodules):
- [`Document_Models_Overview.ipynb`](../../tutorials/models/Document_Models_Overview.ipynb)
- [`Document_Models_Base.ipynb`](../../tutorials/models/Document_Models_Base.ipynb) (`klygo/models/base.py` & `klygo/models/detection/base.py`)
- [`Document_Models_Load.ipynb`](../../tutorials/models/Document_Models_Load.ipynb) (`klygo/models/load.py`)
- [`Document_Models_Metadata.ipynb`](../../tutorials/models/Document_Models_Metadata.ipynb) (`klygo/models/metadata.py`)
- [`Document_Models_Utils.ipynb`](../../tutorials/models/Document_Models_Utils.ipynb) (`klygo/models/utils.py` & `klygo/models/errors.py`)

Focused guides:

- [Native training, resume and reports for 13 backend groups](../training/README.md)
- [Training run directories and checkpoint reload](../training/checkpoints.md)

- [Adding and loading additional models](adding-models.md)
- [Raw, Native and Managed inference](inference-modes.md)
- [Instance ownership and concurrency](thread-safety.md)
- [Hugging Face DETR (closed vocabulary)](api/DETRDetect.md)
- [Hugging Face Grounding DINO](api/GroundingDinoDetect.md)
- [NVIDIA Locate Anything adapter](locate-anything.md)
- [SuperGradients YOLO-NAS](api/SuperGradientsYOLONASDetect.md)
- [Roboflow RF-DETR](api/RFDETRDetect.md)

---

## 1. 3-Tier Architecture & Multi-Backend Matrix

<details open>
<summary><b>3-tier class hierarchy and native backend adapters</b> <i>(Click to expand or collapse)</i></summary>

`klygo.models` separates metadata/state management, task-level inference orchestration, and framework-specific runtime execution into three clean layers:

1. **Layer 1 â€” Abstract Contract ([`BaseModel`](api/BaseModel.md) in `base.py`)**:
   Manages lifecycle state (`LOADING`, `READY`), `metadata`, `details`, `flags`, call-local runtime parameter overrides (`_use_metadata`), Rich terminal inspection (`info()`).
2. **Layer 2 â€” Task Engine ([`Detector`](api/Detector.md) in `detection/base.py`)**:
   Implements the complete object-detection pipeline (`predict()`, unmodified upstream outputs via `native=True`, compact materialized results via `packed=True`, streaming via `stream=True`, coordinate restoration, benchmarking, persistence, and lifecycle controls) and delegates preprocessing and inference to the concrete wrapper and its hooks. Built-in wrappers own native inference and conversion; custom wrappers can implement `forward` directly.
3. **Layer 3 â€” Concrete & Application Wrappers (`detection/detectors/*.py` & custom subclasses)**:
   Before `forward()` runs, `predict()` resolves priority names and `<group>_` prefixes into `self.metadata`. Wrappers then read visible `model_config`, `processor_config`, and `post_config` dictionaries, call the native model explicitly, format its output, and call `outputs.build_detections()`. This keeps routing and model behavior editable in every backend.

See [native execution and compatibility](execution/README.md) for the optional prediction-session hook, module responsibilities and prompt/output contracts.

### Native architectures and additional VLMs

- [`TorchTinyYOLOV2Detect`](api/TorchTinyYOLOV2Detect.md): Tiny YOLOv2 built only with torch.nn.
- [`KerasTinyYOLOV2Detect`](api/KerasTinyYOLOV2Detect.md): the same architecture built only with keras.layers.
- [`Florence2Detect`](api/Florence2Detect.md): Florence-2 generation, box detection and phrase grounding.

The two native architecture entries require a compatible trained checkpoint for
useful predictions; their defaults build random weights. See the
[native architecture guide](execution/native-architectures.md) for loading and verification limits.

### Supported Backend Families

| Backend Family | Dedicated Guide | `backend` Identifier | Upstream Libraries | Representative Models | Built-in / Adapter Capabilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Ultralytics | [Guide](execution/api/ultralytics.md) | `Ultralytics` | `ultralytics` | YOLOv8, YOLO11, YOLO26, YOLO-World, RT-DETR | Native source loader and optional prompt classes |
| Hugging Face | [VLM guide](execution/native-architectures.md) | `Hugging Face` | `transformers`, `torch` | DETR (ResNet-50/101, DC5), Grounding DINO, Locate Anything, Florence-2 (Base/Large) | Label prompts or task prompts; raw native outputs |
| Torchvision | [Guide](execution/api/torchvision.md) | `Torchvision` | `torchvision`, `torch` | Faster R-CNN (MobileNetV3 320/FPN, ResNet50-FPN v2) | List-of-tensor native inputs |
| KerasHub / KerasCV | [Guide](execution/additional-backends.md) | `Keras` | `keras-hub`, `keras-cv` | D-FINE (Nano–XLarge), RetinaNet (v1/v2), YOLOv8 | Native Keras engines and geometry restoration |
| Detectron2 / MMDetection | [Guide](execution/additional-backends.md) | `Detectron2` / `MMDetection` | `detectron2`, `mmdet` | Faster R-CNN (R50/R101/X101), RTMDet (Tiny–X) | Externally configured native transforms |
| TensorFlow / PaddleDetection | [Guide](execution/additional-backends.md) | `TensorFlow` / `PaddleDetection` | `tensorflow`, `ppdet` | SSD MobileNet (4 variants), PP-YOLOE+ (S/M/L/X) | Native preprocessing and payload conversion |
| Native Torch / Keras | [Guide](execution/native-architectures.md) | `PyTorch` / `Keras` | `torch`, `keras` | Tiny YOLOv2 | Architecture built without Hub/CV models; trained weights supplied separately |

</details>

---

## 2. Task-Oriented Cheatsheet (Common AI / User Questions)

<details open>
<summary><b>Task-oriented quick reference</b> <i>(Click to expand or collapse)</i></summary>

| I want to... | Recommended API | Key Parameters / Example |
| :--- | :--- | :--- |
| **Load a built-in registered model by name** | [`load()`](api/load.md) | `detector = models.load("ultralytics/yolov8n")` |
| **Load registered Torchvision Faster R-CNN** | [`load()`](api/load.md) | `detector = models.load("torchvision/faster-rcnn-mobilenet-v3-large-fpn", device="cpu")` |
| **Load an exported model JSON file** | [`load()`](api/load.md) | `detector = models.load("artifacts/models/yolo.json")` |
| **Load compatible weights separately from the model definition** | [`load()`](api/load.md) | `cfg = config.set(config.load("model.json"), "model.weights", "trained.pt"); detector = models.load(cfg)` |
| **Load a model from a persisted `klygo.config` file** | [`load()`](api/load.md) | `detector = models.load(config.load("model.yaml"))` |
| **Wrap an in-memory PyTorch `nn.Module`** | [`load()`](api/load.md) | `wrapper = models.load(torch_module)` |
| **Declare parameter groups and runtime permissions** | [`flags()`](api/flags.md) | `f = models.flags(model=False, processor=True, post=True)` |
| **Allow unprefixed parameter names (`threshold=0.4`)** | [`priority()`](api/priority.md) | `p = models.priority(f, post=("threshold", "iou"))` |
| **Attach descriptive model provenance** | [`details()`](api/details.md) | `d = models.details(name="FasterRCNN", task="Detection", backend="Torchvision", library="torchvision")` |
| **Combine schema flags, priority, and details** | [`metadata()`](api/metadata.md) | `schema = models.metadata(f, priority=p, details=d)` |
| **Bind `model_id`, class, and parameter values** | [`configure()`](api/configure.md) | `cfg = models.configure("coco-v1", metadata=schema, implementation=MyDetector, threshold=0.5)` |
| **Build a custom multi-backend detector** | [`Detector`](api/Detector.md) | `class MyDetector(models.Detector): def forward(self, images, prompt=None): ...` |
| **Pack formatted backend dicts into `Detection` frames** | [`outputs.build_detections()`](../outputs/api/build_detections.md) | `outputs.build_detections(images, records, names=self.names)` |
| **Run batch detection on images, folders, or videos** | [`Detector.predict()`](api/Detector.md) | `dets = detector.predict("images/", prompt=["person"], threshold=0.4)` |
| **Inspect remembered effective inference settings** | [`Detector.predict_config`](api/Detector.md) | `cfg = detector.predict_config  # {'prompt': ['person'], 'threshold': 0.4}` |
| **Inspect requested device and dtype** | [`Detector.metadata`](api/Detector.md) | `print(detector.metadata["model"])` |
| **Stream large videos lazily without filling RAM** | [`Detector.predict()`](api/Detector.md) | `source = media.load("traffic.mp4", stream=True); results = detector.predict(source)` |
| **Overlap parallel image decoding with inference** | [`Detector.predict()`](api/Detector.md) | `results = detector.predict(source, batch=8, workers=2, prefetch=2)` |
| **Pass a source directly to forward** | [`Detector.predict()`](api/Detector.md) | `results = detector.predict("video.mp4", raw=True, threshold=0.35)` |
| **Pack large finite outputs into shared arrays** | [`Detector.predict()`](api/Detector.md) | `results = detector.predict("images/", packed=True)` |
| **Measure model latency (ms) and throughput in isolation** | [`Detector.benchmark()`](api/Detector.md) | `stats = detector.benchmark("sample.jpg", iterations=10, warmup=3)` |
| **Clear an optional remembered prompt** | [`Detector.predict()`](api/Detector.md) | `detector.predict(img, prompt=None)` |
| **Export a loaded model's Klygo configuration** | [`BaseModel.export()`](api/BaseModel.md) | `detector.export("artifacts/model.json")` |
| **Export a registry entry without loading weights** | [`models.export()`](api/export.md) | `models.export("ultralytics/yolo11n", "artifacts/yolo.json")` |
| **Save using the backend** | [Native model persistence](api/Detector.md#native-model-persistence) | `detector.model.save("model.pt")` for Ultralytics |
| **Inspect the default backend environment** | [`get_backend()`](api/get_backend.md) | `models.get_backend()` |
| **Silence noisy framework logs and warnings** | [`suppress_warnings()`](api/suppress_warnings.md) | `with models.suppress_warnings(): ...` |

</details>

---

## 3. Public APIs Reference

<details open>
<summary><b>Base contract and detection engine â€” <code>base.py</code> &amp; <code>detection/base.py</code> (3 exports)</b> <i>(Click to expand)</i></summary>

| API | Description | Example |
| :--- | :--- | :--- |
| [`base`](api/base.md) | Submodule namespace exposing [`BaseModel`](api/BaseModel.md). | [Run](../../examples/models/base.py) |
| [`BaseModel`](api/BaseModel.md) | Abstract base wrapper managing `metadata`, `details`, `flags`, `state`, and configuration export. | [Run](../../examples/models/BaseModel.py) |
| [`Detector`](api/Detector.md) | Base object-detection engine providing `predict()`, `stream=True`, `benchmark()`, `warmup()`, configuration export, and backend dispatch helpers. | [Run](../../examples/models/Detector.py) |

</details>

<details open>
<summary><b>Model resolution, configuration, and backend selection â€” <code>load.py</code> (4 functions)</b> <i>(Click to expand)</i></summary>

| API | Description | Example |
| :--- | :--- | :--- |
| [`load(model, **kwargs)`](api/load.md) | Resolve and instantiate a model from exported JSON, metadata, `Config`, a registry name, or an in-memory module. Weight files and directories are rejected. | [Run](../../examples/models/load.py) |
| [`export(model, output_path="config.json", ...)`](api/export.md) | Resolve a registered model name and write its configuration without loading weights. | [Run](../../examples/models/export.py) |
| [`configure(model_id, ...)`](api/configure.md) | Bind a `model_id`, `implementation` class, and parameter overrides to a validated metadata schema. | [Run](../../examples/models/configure.py) |
| [`get_backend()`](api/get_backend.md) | Return the active `KLYGO_BACKEND` environment setting or `"auto"`. | [Run](../../examples/models/get_backend.py) |

</details>

<details open>
<summary><b>Metadata schema builders â€” <code>metadata.py</code> (4 functions)</b> <i>(Click to expand)</i></summary>

| API | Description | Example |
| :--- | :--- | :--- |
| [`metadata(flags, priority=None, details=None)`](api/metadata.md) | Combine parameter-group `flags`, `priority` aliases, and descriptive `details` into a schema `Box`. | [Run](../../examples/models/metadata.py) |
| [`flags(*groups, **permissions)`](api/flags.md) | Declare parameter groups (`model`, `processor`, `post`) and whether `predict()` may override them at runtime. | [Run](../../examples/models/flags.py) |
| [`priority(flags, **parameters)`](api/priority.md) | Register unprefixed parameter names (such as `threshold` or `iou`) mapped to their owning group. | [Run](../../examples/models/priority.py) |
| [`details(*, name, task, backend, library, ...)`](api/details.md) | Build validated descriptive model metadata (`name`, `task`, `backend`, `library`, plus optional attributes). | [Run](../../examples/models/details.py) |

</details>

<details open>
<summary><b>Utilities and runtime exceptions â€” <code>utils.py</code> &amp; <code>errors.py</code> (4 exports)</b> <i>(Click to expand)</i></summary>

| API | Description | Example |
| :--- | :--- | :--- |
| [`utils`](api/utils.md) | Submodule namespace with metadata normalization, parameter resolution, image/stream resolution, and warning helpers. | [Run](../../examples/models/utils.py) |
| [`errors`](api/errors.md) | Submodule namespace defining `ModelFrameworkError`, `InvalidStateError`, `InvalidConfigError`, `InvalidDeviceError`, and `InvalidDtypeError`. | [Run](../../examples/models/errors.py) |
| [`suppress_warnings(func=None)`](api/suppress_warnings.md) | Context manager and decorator that applies process-wide quiet policy; configure before inference threads. | [Run](../../examples/models/suppress_warnings.py) |

</details>

---

## 4. Custom Detectors with Hooks

Use `models.load()` for supported architectures. A custom adapter is needed only
for an unsupported native model or input/output contract. The example below
accepts a trained PyTorch detector that consumes a list of CHW tensors in [0, 1]
and returns a list of dictionaries with boxes, scores and integer labels.
Supply its native image transform or Compose as `processor`.

```python
import torch

from klygo import models
from klygo.models.detection.hooks import (
    ClassPrompt,
    DetectionOutput,
    TorchvisionInput,
    TorchvisionTransform,
)


class CustomDetector(models.Detector):
    def __init__(self, native_model, processor, names):
        super().__init__(backend="PyTorch", model_id="custom-detector")

        self.model = native_model.eval()
        self.names = dict(names)

        self.prompt_hook = ClassPrompt()
        self.transform_hook = TorchvisionTransform(processor=processor)
        self.input_hook = TorchvisionInput()
        self.output_hook = DetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        kwargs.pop("verbose", None)

        self.prompt_hook(prompt, names=self.names)

        batch = self.transform_hook(images)
        tensors = self.input_hook(batch, model=self.model)

        with torch.inference_mode():
            raw = self.model(tensors, **kwargs)

        return self.output_hook(
            images,
            raw,
            native=native,
            names=self.names,
            metadata={"prompt": prompt},
        )
```

The caller constructs the trained native module and processor. Hooks keep prompt
normalization, device/dtype conversion and output conversion outside native
inference. `names` remains the complete fixed decoder vocabulary; effective open
and generated vocabularies belong to result.names. Native calls preserve backend payloads.

`prepare()` returns names first. `ClassPrompt` retains native IDs; `TextPrompt`,
`GroundingPrompt` and `LocateAnythingPrompt` build IDs from prompt order. Task,
instruction and visual-reference prompts keep their own contracts. Label hooks
handle surrounding spaces and case consistently; result-only labels never update
`model.names`. See the [prompt and vocabulary contract](execution/README.md#prompt-and-vocabulary-contract).

KerasCV configures `keras.Sequential([keras.layers.Resizing(...)])` externally and
passes it into `KerasImageTransform(image_size=..., processor=...)`. Native
processor/Compose objects are likewise supplied to the supported transform hooks.
Tiny YOLOv2 uses `TorchImageBatchTransform` or `KerasImageBatchTransform` to retain
native float32 NHWC batches. The Keras hook supports TensorFlow/tf.keras as well.
KerasHub supplies its native `preprocess_samples`; TensorFlow SSD keeps its
exported preprocessing graph.
See [additional backends](execution/additional-backends.md) for setup and examples.

Output hooks only convert raw predictions and call `build_detections`; they do
not apply additional thresholding, class selection or NMS. Use
`results.copy().keep(...)` or `results.copy().transform(...)` for explicit edits
while retaining the original collection.

Use the [schema builders](api/metadata.md) and [configure](api/configure.md) when
registering a metadata-driven adapter. The [native architecture guide](execution/native-architectures.md)
covers Tiny YOLOv2 and Florence-2; the [Locate Anything guide](locate-anything.md)
covers its pinned dependencies and CUDA requirements.

SuperGradients YOLO-NAS S/M/L and Roboflow RF-DETR Nano/Small/Medium/Large use
native `predict` preprocessing. `SuperGradientsDetectionOutput` converts native
image prediction containers; `SupervisionDetectionOutput` also supports other
backends returning supervision.Detections. Both preserve native output objects
in native mode, and only convert results in managed mode. RF-DETR has its own optional extra; SuperGradients currently has a NumPy
dependency conflict and an experimental manual setup described in the backend guide.

## Registered model names

Use lowercase `backend/model-name` identifiers. Registry names omit `.pt` and
use hyphens instead of underscores. Native `model_id` values, checkpoint paths,
package extras, and `KERAS_BACKEND` remain upstream-specific. Old short names and
provider aliases are no longer registry names. Existing exported metadata JSON
continues to load using its stored native model ID. Custom YOLO `.pt` paths also
remain accepted; prefer `weights=` when selecting a registered architecture.

```python
from klygo import models

model = models.load("ultralytics/yolo11n", weights="artifacts/weights/custom.pt")
models.export("huggingface/grounding-dino-tiny", "artifacts/dino.json")
```

- `ultralytics/yolov8s-world`
- `ultralytics/yolov8s-worldv2`
- `ultralytics/yolov8m-world`
- `ultralytics/yolov8m-worldv2`
- `ultralytics/yolov8l-world`
- `ultralytics/yolov8l-worldv2`
- `ultralytics/yolov8x-world`
- `ultralytics/yolov8x-worldv2`
- `ultralytics/yolov8n`
- `ultralytics/yolov8s`
- `ultralytics/yolov8m`
- `ultralytics/yolov8l`
- `ultralytics/yolov8x`
- `ultralytics/yolo11n`
- `ultralytics/yolo11s`
- `ultralytics/yolo11m`
- `ultralytics/yolo11l`
- `ultralytics/yolo11x`
- `ultralytics/yolo26n`
- `ultralytics/yolo26s`
- `ultralytics/yolo26m`
- `ultralytics/yolo26l`
- `ultralytics/yolo26x`
- `huggingface/locate-anything-3b`
- `torchvision/faster-rcnn-mobilenet-v3-large-fpn`
- `huggingface/grounding-dino-base`
- `huggingface/grounding-dino-tiny`
- `keras-hub/dfine-nano-coco`
- `detectron2/faster-rcnn-r50-fpn`
- `mmdet/rtmdet-tiny`
- `tensorflow/ssd-mobilenet-v2-320-coco`
- `paddledetection/ppyoloe-plus-s-coco`
- `keras-hub/retinanet-resnet50-fpn-coco`
- `keras-cv/yolo-v8-m-pascalvoc`
- `torch/tiny-yolov2-voc`
- `keras/tiny-yolov2-voc`
- `huggingface/florence-2-base`
- `super-gradients/yolo-nas-s`
- `super-gradients/yolo-nas-m`
- `super-gradients/yolo-nas-l`
- `rfdetr/nano`
- `rfdetr/small`
- `rfdetr/medium`
- `rfdetr/large`

Registry model groups omit `config` and `names` placeholders. The native
`model_id` selects architecture/configuration, and class names are derived from
the model or pretrained vocabulary. Class names are not model configuration
parameters and cannot be overridden at load time.

`model.benchmark()` uses its loaded runtime configuration and waits for native
accelerator completion. Its `load_options` report field contains the requested
`device`, `dtype` and `device_map`, while `predict_config` contains the scoped
inference settings. See the [benchmark contract](api/Detector.md#benchmark-runtime-configuration).

### Compatibility benchmark

[`models.benchmark()`](api/benchmark.md) orchestrates the same instance benchmark
across concrete model IDs or caller-owned wrappers. Supply 16 real images and a
real 32-frame video. `preset="compatibility"` selects Level 1; `preset=None` selects
latency measurement. Level 2 `preset="representative"` measures raw/native/managed performance, stage
timing and mAP on COCO128 by default or supplied labeled data. Level 3 remains
unimplemented. Live Colab progress
updates one bounded display; text logs contain only completion timestamps.
See the [runnable example](../../examples/models/benchmark.py).

Pass scalar values or lists to `models.benchmark(device=..., dtype=...,
device_map=...)` to test runtime combinations in separate workers. Non-null maps
own placement and run once per dtype with `device=None`. Per-model `load_options`
replace common axes. Each configuration has its own result and resume checkpoint;
already-loaded wrappers retain their existing runtime and reject sweep options.

The same runtime choices are accepted by `detector.benchmark(...)`: temporary
models reload effective metadata through the shared orchestrator, while the
original instance remains usable. Omit runtime choices to measure that instance
in place. Runtime sweeps return an aggregate report; see [benchmark](api/benchmark.md).

Both benchmark APIs accept `max_log_lines=50` and `log_interval=1` (seconds).
Use `seed=[42, 123]` to combine seeds with runtime choices and retain separate
results/checkpoints. A seed list on an instance reloads temporary models; scalar
seeds measure the current instance when runtime choices are omitted. Display
settings can change on resume; changing the seed grid requires a new run directory.

Benchmark reports retain no input image/video copies. `sources` cases use the
original directory or temporary staging that is cleaned up. Enable
`save_outputs=True` with compatibility `outputs` cases and a save directory to
keep annotated predictions (`outputs/images/*.png`, `outputs/video.mp4`).

## Instance ownership

One active inference session per detector instance. Each inference thread owns
its instances; finish or close streams before reusing an instance. See the
[concurrency contract](thread-safety.md) for native limitations, shared resources,
benchmark seed behavior and validation status.
