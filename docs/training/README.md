# Native model training with Klygo

Klygo provides one task-independent native Torch function:
[`training.torch.train`](api/train.md). It accepts caller-built models, loaders,
optimizer, losses and evaluators for ordinary single-optimizer training. The
legacy Torch/Torchvision detection recipe is retained with EXAMPLE_ACTIVE=False;
its source shows task-specific delegation but is not an active entry point. Only Torch/Torchvision use that optimization loop because they do not supply
a complete native fit/Trainer. All other guides call the backend training API
directly: Trainer.train(), model.fit(), model.train() or the native research loop.

```python
from klygo import training

# model, loader, optimizer and criterion belong to the caller.
report = training.torch.train(
    model, loader, optimizer, criterion=criterion,
    epochs=10, output="artifacts/runs/custom",
)
```

For YOLO data, see the [active Faster R-CNN guide](torchvision.md), which uses
conversion and native CocoDetection directly.

See the [complete runnable example](../../examples/training/train.py),
[API contract](api/train.md), [training tutorial](../../tutorials/training/Document_Training_Torch.ipynb),
and [overview](../../tutorials/training/Document_Training_Overview.ipynb).
`examples.training.torch_detection.train` is now an inactive archived example,
not a second public package API or an executable training route. Training snippets use library APIs directly and do not import repository example helpers.

## Choose a complete backend guide

Keras guides provide independent Torch and TensorFlow cells with explicit
placement. Native dataset loaders are preferred (for example CocoDetection for
HF); public Klygo loaders cover formats without a suitable native reader.

Every guide covers setup/data, initialization, complete native training code,
native resume, weight layout, reload/reports and explicit validation status.
Configuration and checkpoint metadata stay in named dictionaries where needed;
framework-native configs/processors are retained rather than hidden in a common trainer.
Choose the guide matching the architecture actually saved in your checkpoint.

| Backend | Representative models.load ID | Guide | Training entry | Report format |
| --- | --- | --- | --- | --- |
| Torch | `torch/tiny-yolov2-voc` | [Torch](torch.md) | training.torch.train() | `torch` |
| Torchvision | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | [Torchvision](torchvision.md) | training.torch.train() | `torch` |
| Hugging Face | `huggingface/detr-resnet-50` | [Hugging Face](huggingface.md) | Transformers Trainer.train() | `transformers` |
| Ultralytics | `ultralytics/yolo11n` | [Ultralytics](ultralytics.md) | YOLO.train() / native yolo CLI | `yolo` |
| Keras | `keras/tiny-yolov2-voc` | [Keras](keras.md) | Keras compile() + fit() | `keras` |
| KerasCV | `keras-cv/yolo-v8-m-pascalvoc` | [KerasCV](keras-cv.md) | Native compile() + fit() | `keras` |
| KerasHub | `keras-hub/retinanet-resnet50-fpn-coco` | [KerasHub](keras-hub.md) | Native compile() + fit() | `keras` |
| RF-DETR | `rfdetr/nano` | [RF-DETR](rfdetr.md) | Native Python / Lightning CLI | `rfdetr` |
| Detectron2 | `detectron2/faster-rcnn-r50-fpn` | [Detectron2](detectron2.md) | Native Python registration + Trainer | `detectron2` |
| MMDetection | `mmdet/rtmdet-tiny` | [MMDetection](mmdetection.md) | Native Python / tools/train.py | `mmdet` |
| SuperGradients | `super-gradients/yolo-nas-s` | [SuperGradients](super-gradients.md) | Native Python / recipe CLI | `super_gradients` |
| TensorFlow OD | `tensorflow/ssd-mobilenet-v2-320-coco` | [TensorFlow OD](tensorflow.md) | TF OD model_lib_v2.train_loop() | `tensorflow` |
| PaddleDetection | `paddledetection/ppyoloe-plus-s-coco` | [PaddleDetection](paddledetection.md) | Native Trainer.train() / tools/train.py | `paddledet` |

[D-FINE](dfine.md) has its own target/loss/patch guide under KerasHub.
[Dataset layouts and native conversion](data.md), [checkpoint discovery](checkpoints.md),
[execution evidence](validation.md)
are common references.

## End-to-end flow

1. Install only the chosen backend in a compatible environment. The 13 backend
   groups do not need to coexist. Follow the pinned environment/patch details in
   validation; installing Klygo alone does not install every native trainer.
2. Prepare disjoint train/val/test splits and the exact label order. Configure
   class count and graph before training. Preserve genuine background samples.
3. Train through the backend. Save native full-state checkpoints for resume,
   native inference exports, names/configuration and CSV/event logs together.
4. Resume through the native trainer using full optimizer state. `models.load`
   is inference loading, not training resume.
5. Load the completed run into the matching Klygo wrapper. Read native logs with
   the matching report format. Keep test data out of checkpoint selection.

From the checkout root, the Torch example environment can start with:

```bash
python -m pip install -e ".[torch,training-reports]"
```

Each guide lists its additional native dependencies. MMCV/Detectron2/TF OD/SG/
Paddle have version constraints or compiled components requiring separate setup.
The example recipes use public Klygo APIs for data, inference and reporting while
the backend owns optimization. There is no training `device_map` abstraction.

## One run directory for inference and reports

```python
from klygo import models, reports

run = "artifacts/runs/torch"
detector = models.load("torch/tiny-yolov2-voc", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="torch")
print(detector.names)
print(report["best_epoch"])
print(report["best_metrics"])
print(report["history"])
```

A portable run retains the real graph/config, vocabulary, preprocessing and native
checkpoint companions. HF saves model **and processor** to `export/`; TF OD must
export SavedModel before inference; Paddle needs training YAML + `.pdparams`;
plain Torch checkpoints must retain architecture and names. See each exact tree.

A best inference artifact can omit optimizer state. Its name does not guarantee
that every backend selected the same metric. `reports.load()` reads logs and
returns a dictionary regardless of the backend trainer's own return type.
Absent AP/loss/time values remain missing instead of being inferred from weights.

## Native CLI scope

Only backend-provided training commands are listed as CLI: Ultralytics yolo,
RF-DETR's installed Lightning entry, and the shipped MMDetection,
SuperGradients and PaddleDetection training entries. Paths to native upstream
tools belong to their matching checkout, not this repository.

Torch, Torchvision, Keras, KerasCV, KerasHub and TensorFlow use the Python calls
shown in their guides. A test/example script accepting arguments is not a
library training CLI and is not documented as one. Detectron2 dataset
registration and native Trainer setup are shown in Python.

## Coverage and evidence

The historical T4 record contains representative native train/resume results for
13 groups, plus World and D-FINE diagnostics. It does not establish all models,
new documentation recipes, every device/dtype, or every directory reload path.
New guide snippets distinguish native-source review from actual execution.
Tiny architectures are execution examples, not pretrained accuracy benchmarks.

Grounding DINO, Florence-2 and Locate Anything currently have inference wrappers
but no complete task-specific training recipe in this guide. YOLO-World also needs
its own open-vocabulary trainer/data contract, described in the Ultralytics guide;
changing a closed-vocabulary checkpoint name is not a complete training recipe.
The generic Torch training notebooks are available above; their local execution
is separate from Colab/GPU acceptance of these backend recipes.
