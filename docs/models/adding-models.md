# Adding and Loading Additional Models

Klygo ships with **67 registered checkpoints** across 13 frameworks, but you do not need to wait for a registry update to run another checkpoint, fine-tuned weight file, or custom architecture.

Choose the lightest path that fits your model:

1. **Same backend, custom weights** -> pass `weights=` directly to `models.load()`.
2. **Same backend, another upstream checkpoint/config ID** -> export a base config and override `model_id` (zero subclassing).
3. **Permanent registry entry (contributors/forks)** -> add an entry to `klygo/models/models.json`.
4. **Unsupported framework or custom architecture** -> subclass `models.Detector` and register with `models.configure()`.

---

## 1. Load Custom Weights with a Registered Model

When your checkpoint uses the same architecture as a registered entry, pass `weights=` directly to [`models.load()`](api/load.md):

```python
from klygo import models

# Custom-trained Ultralytics YOLO or RT-DETR weights
yolo = models.load("ultralytics/yolo11n", weights="artifacts/weights/best.pt", device="cuda")

# Custom RF-DETR weights
rfdetr = models.load("rfdetr/base", weights="artifacts/weights/rfdetr_custom.pth", device="cuda")

# Custom Torchvision Faster R-CNN state_dict
rcnn = models.load(
    "torchvision/faster-rcnn-resnet50-fpn-v2",
    weights="artifacts/weights/rcnn_state.pt",
    device="cuda",
)
```

---

## 2. Run Another Upstream Checkpoint Without Subclassing

Most built-in adapters read `self.model_id` dynamically (`YOLODetect`, `DFineDetect`, `KerasHubRetinaNetDetect`, `Florence2Detect`, `GroundingDinoDetect`, `Detectron2FasterRCNNDetect`, `MMDetRTMDetDetect`, `PaddlePPYOLOEDetect`, `TensorFlowSSDMobileNetV2Detect`).

You can load any compatible upstream checkpoint without editing Klygo by exporting a base config with [`models.export()`](api/export.md), updating `model_id` with `config.set()`, and calling [`models.load()`](api/load.md):

```python
from klygo import config, models

# Example A: Load another Ultralytics generation (e.g., YOLOv10 or YOLO12)
cfg_path = models.export("ultralytics/yolo11n", "artifacts/models/yolo12n.json", overwrite=True)
cfg = config.set(config.load(cfg_path), "model_id", "yolo12n.pt")
detector = models.load(cfg, device="cuda")

# Example B: Load Detectron2 RetinaNet from the official Model Zoo
d2_path = models.export("detectron2/faster-rcnn-r50-fpn", "artifacts/models/d2_retinanet.json", overwrite=True)
d2_cfg = config.set(config.load(d2_path), "model_id", "COCO-Detection/retinanet_R_50_FPN_3x.yaml")
d2_detector = models.load(d2_cfg, device="cuda")

# Example C: Load another MMDetection config (e.g., RetinaNet R50-FPN)
mm_path = models.export("mmdet/rtmdet-tiny", "artifacts/models/mmdet_retinanet.json", overwrite=True)
mm_cfg = config.set(config.load(mm_path), "model_id", "retinanet_r50_fpn_2x_coco")
mm_detector = models.load(mm_cfg, device="cuda")

# Example D: Load a KerasHub D-FINE Objects365 preset
dfine_path = models.export("keras-hub/dfine-small-coco", "artifacts/models/dfine_obj365.json", overwrite=True)
dfine_cfg = config.set(config.load(dfine_path), "model_id", "dfine_small_obj365")
dfine_detector = models.load(dfine_cfg, device="cuda")

# Example E: Load a TensorFlow 2 Detection Model Zoo SavedModel archive
tf_path = models.export("tensorflow/ssd-mobilenet-v2-320-coco", "artifacts/models/efficientdet_d0.json", overwrite=True)
tf_cfg = config.load(tf_path)
tf_cfg = config.set(tf_cfg, "model_id", "efficientdet_d0_coco17_tpu-32")
tf_cfg = config.set(
    tf_cfg,
    "model.archive_url",
    "https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/efficientdet_d0_coco17_tpu-32.tar.gz",
)
tf_detector = models.load(tf_cfg, device="cuda")
```

You can also save the updated configuration with `config.save(...)` and reload it later directly via `models.load("artifacts/models/my_model.json")`.

---

## 3. Add a Permanent Entry to `klygo/models/models.json`

To register a model permanently in a fork or pull request:

1. **Pick a canonical registry name** matching `^[a-z0-9-]+/[a-z0-9-]+$` (for example, `mmdet/retinanet-r50-fpn`).
2. **Add the entry to `klygo/models/models.json`**:
   - Use a **standalone entry** for a single checkpoint:

```json
"mmdet/retinanet-r50-fpn": {
  "class": "klygo.models.detection.MMDetRTMDetDetect",
  "model_id": "retinanet_r50_fpn_2x_coco",
  "details": {
    "name": "MMDetection RetinaNet R50-FPN 2x COCO",
    "task": "Object-Detection",
    "backend": "MMDetection",
    "library": "mmdet"
  },
  "flags": {
    "model": false,
    "post": true
  },
  "priority": {
    "model": ["device", "dtype", "weights", "pipeline"],
    "post": ["threshold"]
  },
  "model": {
    "weights": null,
    "pipeline": null,
    "device": null,
    "dtype": null
  },
  "post": {
    "threshold": 0.25
  }
}
```

   - Or group shared size variants under a wildcard key with `"option"` (as done for `ultralytics/rtdetr-?` and `ultralytics/yolo11?`).
3. **Update registry tests and docs**:
   - Add the new `(registry_name, native_model_id)` mapping and update the expected count in `test/models/test_metadata.py`.
   - Document the new entry in the registered models table in `README.md`.
4. **Verify compatibility**:

```python
from klygo import models

report = models.benchmark(
    ["mmdet/retinanet-r50-fpn"],
    preset="compatibility",
    device="cuda",
    save="artifacts/compatibility_check",
)
assert report["passed"]
```

---

## 4. Subclass `models.Detector` for an Unsupported Backend

Only create a custom subclass when no existing adapter matches the model's input/output contract. Inherit [`models.Detector`](api/Detector.md), implement `forward(self, images, prompt=None, native=False, **kwargs)`, and bind metadata with [`models.configure()`](api/configure.md):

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
    def __init__(self, metadata=None, **kwargs):
        super().__init__(metadata=metadata, backend="PyTorch", **kwargs)

        self.model = load_my_native_model(self.model_id).eval()
        self.names = {0: "person", 1: "car"}

        self.prompt_hook = ClassPrompt()
        self.transform_hook = TorchvisionTransform(processor=my_image_processor)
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


flags = models.flags(model=False, post=True)
schema = models.metadata(
    flags,
    priority=models.priority(flags, post=("threshold",)),
    details=models.details(
        name="CustomDetector",
        task="Object-Detection",
        backend="PyTorch",
        library="torch",
    ),
)
spec = models.configure(
    "my-custom-checkpoint",
    metadata=schema,
    implementation=CustomDetector,
    threshold=0.35,
)
detector = models.load(spec)
```

Once loaded, run the built-in 12-module compatibility suite to verify streaming, batching, coordinate restoration, state isolation, and cleanup:

```python
report = detector.benchmark(preset="compatibility", save="artifacts/custom_compat")
```

See also:
- [`docs/models/README.md`](README.md) for the full 3-tier `klygo.models` reference.
- [`docs/models/execution/README.md`](execution/README.md) for hook, prompt, and native-output contracts.
- [`docs/models/execution/additional-backends.md`](execution/additional-backends.md) for backend-specific setup notes.
