# Native model training with Klygo

Train using the backend's own model, loss, optimizer and trainer. Klygo loads
its native outputs for inference and reads training logs through `reports.load`.
There is no common Klygo Trainer, universal `fit`, or universal `train` CLI.
Functions under `examples/training/` are executable recipes, not package APIs.

## Choose a complete backend guide

Every guide covers data/IDs, initialization, full training code or a shared full
implementation, native resume, CLI availability, directory layout and reload.
Choose the guide matching the architecture actually saved in your checkpoint.

| Backend | Representative models.load ID | Guide | Training entry | Report format |
| --- | --- | --- | --- | --- |
| Torch | `torch/tiny-yolov2-voc` | [Torch](torch.md) | Repository CLI / native loop | `torch` |
| Torchvision | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | [Torchvision](torchvision.md) | Repository CLI / native losses | `torch` |
| Hugging Face | `huggingface/detr-resnet-50` | [Hugging Face](huggingface.md) | Repository CLI / Trainer | `transformers` |
| Ultralytics | `ultralytics/yolo11n` | [Ultralytics](ultralytics.md) | Native yolo / repository CLI | `yolo` |
| Keras | `keras/tiny-yolov2-voc` | [Keras](keras.md) | Repository CLI / compile + fit | `keras` |
| KerasCV | `keras-cv/yolo-v8-m-pascalvoc` | [KerasCV](keras-cv.md) | Repository family CLI / fit | `keras` |
| KerasHub | `keras-hub/retinanet-resnet50-fpn-coco` | [KerasHub](keras-hub.md) | Repository family CLI / fit | `keras` |
| RF-DETR | `rfdetr/nano` | [RF-DETR](rfdetr.md) | Native Python / Lightning CLI | `rfdetr` |
| Detectron2 | `detectron2/faster-rcnn-r50-fpn` | [Detectron2](detectron2.md) | Native Python registration + Trainer | `detectron2` |
| MMDetection | `mmdet/rtmdet-tiny` | [MMDetection](mmdetection.md) | Native Python / tools/train.py | `mmdet` |
| SuperGradients | `super-gradients/yolo-nas-s` | [SuperGradients](super-gradients.md) | Native Python / recipe CLI | `super_gradients` |
| TensorFlow OD | `tensorflow/ssd-mobilenet-v2-320-coco` | [TensorFlow OD](tensorflow.md) | Native Python / model_main_tf2.py | `tensorflow` |
| PaddleDetection | `paddledetection/ppyoloe-plus-s-coco` | [PaddleDetection](paddledetection.md) | Native YAML / tools/train.py | `paddledet` |

[D-FINE](dfine.md) has its own target/loss/patch guide under KerasHub.
[Dataset layouts and native conversion](data.md), [checkpoint discovery](checkpoints.md),
[full shared recipe helpers](recipe-helpers.md), and [execution evidence](validation.md)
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

## CLI scope and working directory

Repository commands use `python -m examples.training.NAME` from this checkout.
`tools/train.py` belongs to the named upstream checkout. Commands use absolute
paths when switching repositories. Bash environment prefixes are Linux/Colab
syntax; PowerShell sets `$env:KERAS_BACKEND` on a preceding line.
A CLI is listed only where it exists; native registration/configuration is still
required. Use `--help` from the exact installed backend version.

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
No standalone training notebooks are added or claimed to have run on Colab here.
