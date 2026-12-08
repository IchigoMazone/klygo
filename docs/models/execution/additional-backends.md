# Concrete detection models across backends

These entries construct named model architectures and load official pretrained
weights by default. All inherit `models.Detector`, use shared input/prompt/output
hooks and preserve the backend forward output when `native=True`.

| Model ID for models.load | Wrapper | Actual model |
| --- | --- | --- |
| `detectron2/faster-rcnn-r50-fpn` | `Detectron2FasterRCNNDetect` | Detectron2 Faster R-CNN R50-FPN 3x COCO |
| `mmdet/rtmdet-tiny` | `MMDetRTMDetDetect` | MMDetection RTMDet Tiny 8xb32 300e COCO |
| `tensorflow/ssd-mobilenet-v2-320-coco` | `TensorFlowSSDMobileNetV2Detect` | TensorFlow SSD MobileNet V2 320x320 COCO17 |
| `paddledetection/ppyoloe-plus-s-coco` | `PaddlePPYOLOEDetect` | PaddleDetection PP-YOLOE+ CSPResNet-S 80e COCO |
| `keras-hub/retinanet-resnet50-fpn-coco` | `KerasHubRetinaNetDetect` | KerasHub RetinaNet ResNet50-FPN COCO |
| `super-gradients/yolo-nas-s` | `SuperGradientsYOLONASDetect` | SuperGradients YOLO-NAS S COCO |
| `rfdetr/nano` | `RFDETRDetect` | Roboflow RF-DETR Nano COCO |
| `keras-cv/yolo-v8-m-pascalvoc` | `KerasCVYOLOV8Detect` | KerasCV YOLOv8-M Pascal VOC |

The KerasCV YOLOv8 wrapper is distinct from Ultralytics YOLO. Detectron2 Faster
R-CNN is distinct from the existing Torchvision Faster R-CNN wrapper.

## Detectron2 Faster R-CNN

Install PyTorch and Detectron2 from its official installation guide.

```python
from klygo import models

detector = models.load("detectron2/faster-rcnn-r50-fpn", device="cuda:0")
results = detector.predict("image.jpg", prompt=["person"], threshold=0.4)
```

The default config is `COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml` and the
checkpoint comes from the Detectron2 model zoo. The config path is already
the native `model_id`; it is not duplicated under `model.config`. A `weights`
override selects a compatible checkpoint. The wrapper configures ResizeShortestEdge
then passes it to `Detectron2Transform(processor=..., input_format=...)`.
The transform retains source dimensions; `Detectron2Input` only creates tensors
on the current model device/dtype. Native output is the original `list[dict]` containing
`Instances`. Managed output retains axis-aligned boxes, scores and labels.

[Detectron2 installation](https://detectron2.readthedocs.io/en/latest/tutorials/install.html)
and [model zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md).

## MMDetection RTMDet Tiny

Install MMDetection 3.x with compatible PyTorch, MMCV and MMEngine versions.

```python
from klygo import models

detector = models.load("mmdet/rtmdet-tiny", device="cuda:0")
results = detector.predict("image.jpg", threshold=0.4)
```

The adapter loads `rtmdet_tiny_8xb32-300e_coco` using `DetInferencer`, which
resolves its real config and pretrained checkpoint from the MMDetection model
zoo. The underlying model then runs `test_step()` with `MMDetectionInput`.
The original test pipeline is copied before changing its image loader. The
wrapper builds `Compose` and supplies it to `MMDetectionTransform(processor=...)`;
`MMDetectionInput` only collates the packed records. A ready callable processor
or Compose can also be passed as `model_pipeline`, without composing it again.
Native returns the actual `list[DetDataSample]` from `test_step()`.

For local architecture configs, set the exported metadata `model_id` to the
config path and pass compatible `weights`; no separate `model.config` is needed.
A nonstandard test loader requires an explicit ndarray-compatible
`model_pipeline` including `PackDetInputs`.

[MMDetection inference guide](https://mmdetection.readthedocs.io/en/latest/user_guides/inference.html)
and [RTMDet checkpoints](https://github.com/open-mmlab/mmdetection/tree/main/configs/rtmdet).

## TensorFlow SSD MobileNet V2

Install TensorFlow. The first load downloads the official SSD MobileNet V2
320x320 COCO17 archive and extracts its SavedModel under
`artifacts/models/tensorflow/`.

```python
from klygo import models

detector = models.load("tensorflow/ssd-mobilenet-v2-320-coco")
results = detector.predict("image.jpg", prompt=["person"], threshold=0.4)
```

`directory` can select an already downloaded compatible SavedModel. The graph
must accept one named NHWC uint8 RGB image input, retain its own preprocessing,
and produce the TensorFlow Object Detection API output fields. The standard
sparse COCO category IDs are preserved. Native returns the original dictionary
of signature tensors. Managed boxes are scaled from normalized yxyx to pixel
xyxy using the original image size. For fixed spatial TensorSpecs, the wrapper constructs a real tf.keras Sequential
with Resizing to fit each source image to the signature dimensions, followed by
rounding before uint8 packing.

`TFDetectionTransform(processor=...)` accepts an external `tf.keras.Sequential`
pipeline and applies it to each HWC image before stacking. `TFDetectionInput`
then only casts/packs the batch against the signature TensorSpec. The SSD wrapper
constructs `tf.keras.Sequential([tf.keras.layers.Resizing(...)])` when the
signature has fixed height and width. Dynamic signatures retain the graph-owned
resize. Neither path adds Rescaling: the graph expects uint8 RGB in [0, 255]
and owns normalization.

For custom float-input TensorFlow adapters, configure preprocessing explicitly:

```python
import tensorflow as tf
from klygo.models.detection.hooks import TFDetectionTransform, TFDetectionInput

processor = tf.keras.Sequential([
    tf.keras.layers.Resizing(320, 320, data_format="channels_last"),
    tf.keras.layers.Rescaling(1.0 / 255),
])
transform = TFDetectionTransform(processor=processor)
input_hook = TFDetectionInput(
    spec=tf.TensorSpec((None, 320, 320, 3), tf.float32),
    input_name="images",
)
```

This float-input pipeline is for a model expecting normalized float images;
the built-in uint8 SSD signature keeps its existing graph preprocessing.

[Official TensorFlow model zoo](https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf2_detection_zoo.md).

## PaddleDetection PP-YOLOE+ S

Install PaddlePaddle and PaddleDetection release/2.8 dependencies in an isolated
environment. The adapter uses `ppdet.model_zoo.get_model()` to build the actual
Paddle Layer and load the official pretrained checkpoint.

```python
from klygo import models

detector = models.load("paddledetection/ppyoloe-plus-s-coco", device="gpu:0")
results = detector.predict("image.jpg", batch=4, threshold=0.4)
```

The source model ID is `ppyoloe/ppyoloe_plus_crn_s_80e_coco`.
The wrapper constructs native `Compose` and `BatchCompose` pipelines from
TestReader, including its batch transforms and `collate_batch` policy, then
passes them explicitly to `PaddleDetectionTransform(sample_pipeline=...,
batch_pipeline=...)`. The hook does not parse configuration or build pipelines. Decoded RGB images retain float32 shape and scale
metadata. Caller-owned image arrays are copied before in-place transforms.
The wrapper calls `batch = transform_hook(images)` explicitly, then
`inputs = input_hook(batch, model=self.model)`. `PaddleDetectionInput` converts
the transformed batch to Paddle tensors on the model's current parameter place.
The transform exposes `sample_pipeline` and `batch_pipeline` for inspection.
Native returns the original
`bbox`/`bbox_num` dictionary from the Paddle Layer. Managed output uses the
concatenated detection output hook. `weights` accepts a compatible checkpoint;
`load_weights=False` explicitly builds untrained architecture weights.

[PP-YOLOE+ model zoo](https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.8/configs/ppyoloe).

## KerasHub RetinaNet and KerasCV YOLOv8

Select `KERAS_BACKEND=torch` or `KERAS_BACKEND=tensorflow` before importing Keras
or Klygo. Install
`klygo[keras-hub]` or `klygo[keras-cv]` respectively. KerasHub's installed
preprocessing stack may additionally require TensorFlow and tensorflow-text,
including when the compute engine is Torch. Use a platform supported by that
preprocessing stack.

For KerasCV with the Torch engine, install a matching Torchvision version too.
KerasCV's native non-maximum suppression calls Torchvision in that engine.

```python
import os
os.environ["KERAS_BACKEND"] = "torch"

from klygo import models

retinanet = models.load("keras-hub/retinanet-resnet50-fpn-coco", device="cpu")
retina_results = retinanet.predict("image.jpg", threshold=0.4)

yolo = models.load("keras-cv/yolo-v8-m-pascalvoc", device="cpu")
yolo_results = yolo.predict("image.jpg", prompt=["person"], threshold=0.4)
```

Built-in Keras wrappers use `.to(device)` with Torch or a native construction
device scope with TensorFlow. Dtype is configured in the Keras constructor.
Install TensorFlow separately when selecting that backend.
RetinaNet uses `keras_hub.models.RetinaNetObjectDetector.from_preset()` and its
model-owned image converter. The COCO preset has 91 class slots and preserves
sparse COCO category IDs. The wrapper assigns that preset vocabulary directly.

KerasCV uses `keras_cv.models.YOLOV8Detector.from_preset("keras-cv/yolo-v8-m-pascalvoc")`,
a real pretrained 20-class detector. `KerasImageInput` creates the tensor,
then an externally composed `keras.Sequential([keras.layers.Resizing(...)])`
stretches it to 640x640. The wrapper passes that pipeline into
`KerasImageTransform(image_size=..., processor=processor)`; the hook does not
configure or perform preprocessing of its own.

```python
from klygo.models.detection.hooks import KerasImageTransform

image_size = (640, 640)
processor = keras.Sequential([
    keras.layers.Resizing(*image_size, data_format="channels_last"),
])
transform = KerasImageTransform(image_size=image_size, processor=processor)
```

The output hook uses the transform's exposed `image_size` to restore coordinates. The shared private Keras batch runner also
serves D-FINE, avoiding duplicated batch, decoder and source-order handling.
Native returns the original forward payload before decode_predictions. The
decoder runs only for managed output. Mixed-size native inputs produce one raw
payload per size group.

[KerasHub RetinaNet](https://keras.io/keras_hub/api/models/retinanet/retinanet_object_detector/)
and [KerasCV YOLOv8](https://keras.io/examples/vision/yolov8/).

## Native usage

```python
from PIL import Image

image = Image.open("image.jpg").convert("RGB")
raw = detector.predict(image, native=True, verbose=False)
```

Native mode retains input preparation and skips Klygo output conversion and
filtering. Backend-internal decoding, when part of its forward API, still runs.

## Examples and tests

- [Detectron2 example](../../../examples/models/detectron2_faster_rcnn.py)
- [MMDetection example](../../../examples/models/mmdet_rtmdet.py)
- [TensorFlow example](../../../examples/models/tensorflow_ssd_mobilenet_v2.py)
- [PaddleDetection example](../../../examples/models/paddle_ppyoloe.py)
- [KerasHub RetinaNet example](../../../examples/models/keras_hub_retinanet.py)
- [KerasCV YOLOv8 example](../../../examples/models/keras_cv_yolov8.py)
- [Regression tests](../../../test/models/test_additional_backends.py)

Install the local checkout using `pip install -e .` before running examples,
or add the repository root to PYTHONPATH. Pretrained loading may download model
assets. Tests cover loader arguments, input geometry, label maps and native
object identity. TensorFlow tests export and reload a real small local model;
backend doubles cover stacks unavailable on the host.

## Transform hooks and custom processors

All transform hooks live in `models.detection.hooks`. Configure native processors
in the wrapper before passing them to a hook. A single callable and a native
Compose use the same interface; a Python list of steps must first be composed
by the corresponding library.

| Hook | Processor contract | Used by default |
| --- | --- | --- |
| `TorchvisionTransform` | RGB PIL image to CHW tensor in [0, 1], e.g. ToTensor or Compose | Faster R-CNN |
| `Detectron2Transform` | Native get_transform/apply_image augmentation, or HWC image callable | Detectron2 Faster R-CNN |
| `MMDetectionTransform` | BGR ndarray record to PackDetInputs record, using a single callable or Compose | RTMDet |
| `PaddleDetectionTransform` | Separate sample and batch pipelines built outside the hook | PP-YOLOE |
| `KerasImageTransform` | Supplied processor/Sequential plus target image_size | KerasCV YOLOv8 |
| `TFDetectionTransform` | Optional tf.keras processor, HWC images to native NHWC tensors | TF SSD (RGB packing only by default) |
| `ProcessorTransform` | Native positional/keyword signature, original return object | KerasHub preprocess_samples and custom workflows |

D-FINE and KerasHub RetinaNet pass `model.preprocess_samples` to ProcessorTransform.
Grounding DINO and Locate Anything retain their processor workflows. TensorFlow
SSD exposes TFDetectionTransform for RGB packing, while resize/normalization
remain inside its SavedModel graph by default. YOLO and YOLO-World retain
Ultralytics predictor preprocessing.

For an explicitly customized workflow, a native processor can be wrapped without
changing its signature or result:

```python
from klygo import models

# In a custom Detector's initialization, after loading its native processor:
self.transform_hook = models.detection.hooks.ProcessorTransform(
    processor=self.processor,
)
# In that custom forward, instead of the original processor call:
inputs = self.transform_hook(images=images, text=text, return_tensors="pt")
```

`ProcessorTransform` does not add letterboxing, tokenization, device placement
or coordinate restoration: the supplied processor owns its native behavior.
When replacing image geometry, the model/output hook must receive matching
metadata to restore boxes. In particular, Detectron2's source-size restoration
handles resize; arbitrary custom crops/padding need their own coordinate mapping.
The Torchvision, Detectron2 and MMDetection input hooks now consume transformed
records/tensors rather than processing source images themselves.

Native Tiny YOLOv2 processors are likewise configured outside their batch hooks.
`TorchImageBatchTransform` retains Torch tensors and `KerasImageBatchTransform`
retains the selected Keras engine's tensors, including TensorFlow. See
[native architectures](native-architectures.md). KerasHub D-FINE and RetinaNet
explicitly pass their existing `model.preprocess_samples` into `ProcessorTransform`.
The TensorFlow SSD signature already includes preprocessing in its graph, so its
wrapper only packs the signature inputs and does not add a second resize/scale.

## SuperGradients YOLO-NAS

SuperGradients 3.7.1 pins NumPy <=1.23, while Klygo requires NumPy >=2.
There is no resolver-compatible extra: the adapter is experimental until upstream
updates its dependencies. A manual research environment can install SuperGradients
first on Python 3.10, then install Klygo with `pip install --no-deps klygo` and
supply Klygo's remaining dependencies separately. This bypasses declared NumPy
requirements, is unsupported by the resolver, and has not been runtime-validated
here. Do not use this procedure in an existing application environment.
Upstream SuperGradients 3.7.1 pins NumPy <=1.23, ONNX 1.15 and ONNX Runtime 1.15;
installing it into a modern TensorFlow/RF-DETR environment may not resolve.
The wrapper builds the real `super_gradients.training.models.get("yolo_nas_s",
pretrained_weights="coco")`; `-m` and `-l` registry variants select their own architectures.

```python
from klygo import models

detector = models.load("super-gradients/yolo-nas-s", device="cpu")
results = detector.predict("image.jpg", threshold=0.3, iou=0.6, post_fp16=False)
raw = detector.predict("image.jpg", native=True)
```

Native returns the original ImagesDetectionPrediction. `threshold` maps to `conf`;
IoU/NMS and confidence remain in SuperGradients' predictor. Its native processor
owns resize/normalization, so no second input transform is inserted. `weights`
selects checkpoint_path and disables the default COCO download. `model_processing`
is forwarded to set_dataset_processing_params for checkpoints lacking processor
metadata. Class names come from the native model processing metadata.
`SuperGradientsDetectionOutput` only converts each public image prediction's
bboxes_xyxy, confidence and labels through the standard detection builder.

## Roboflow RF-DETR

Install `pip install "klygo[rfdetr]"` for RF-DETR 1.13.x. Supported IDs are
`rfdetr/base`, `rfdetr/nano`, `rfdetr/small`, `rfdetr/medium` and `rfdetr/large`.

```python
from klygo import models

detector = models.load("rfdetr/nano", device="cpu")
results = detector.predict("image.jpg", threshold=0.5, post_antialias=False)
raw = detector.predict("image.jpg", native=True)
```

The wrapper instantiates the named native RFDETR class. Native mode preserves
single-image supervision.Detections versus batch lists, and passes the original
source to the native predictor. Managed mode uses Klygo batching and media loading.
RF-DETR owns its preprocessing/postprocessing. `SupervisionDetectionOutput`
converts xyxy/confidence/class_id and optional class_name data; it also works
with other detection backends producing the same public representation.

COCO native IDs are preserved rather than enumerating the compact class_names
list: dog remains ID 18 and toothbrush ID 90. Class names come from the native
model. The predictor's result data is never changed. `weights` maps
to pretrain_weights; `pretrain_weights=None` explicitly builds random weights.
Requested runtime values remain in `detector.metadata["model"]`. Inspect the native
model or precision predictor for its current state. An explicit RF-DETR `dtype`
is passed unchanged to `model.inference(compile=False, dtype=...)`.

Class prompts in both adapters select/validate `model.names`; they do not add a
second class filter. Use `results.copy().keep(...)` for explicit result selection.

- [SuperGradients API](../api/SuperGradientsYOLONASDetect.md)
- [RF-DETR API](../api/RFDETRDetect.md)
- [SuperGradients source](https://github.com/Deci-AI/super-gradients/blob/master/YOLONAS.md)
- [RF-DETR source](https://rfdetr.roboflow.com/learn/run/detection/)

## Minimal model configuration

Registry entries do not include `config` or `names` placeholders. Native
`model_id` selects the architecture/preset/config, and wrappers obtain class
names from upstream metadata or their known pretrained vocabulary. Class names
are not accepted as model configuration. Detectron2 reads its dataset catalog;
MMDetection reads the checkpoint dataset metadata.

```python
from klygo import files, models

models.export("mmdet/rtmdet-tiny", "artifacts/rtmdet.json")
definition = models.configure(
    "path/to/custom_config.py",
    metadata=files.load("artifacts/rtmdet.json", verbose=False),
)
detector = models.load(
    definition,
    weights="path/to/custom_checkpoint.pth",
)
```

RF-DETR 1.13 can expose a reserved background slot at low confidence. Managed
conversion omits that non-object slot when it is absent from the foreground
vocabulary. A mapped foreground ID is retained (including sparse COCO ID 90).
Native output remains the exact upstream object, including any background rows.
This conversion does not impose a confidence threshold or NMS.
