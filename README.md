<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/icon/klygo_icon_background_light.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/icon/klygo_icon_background_dark.png">
    <img alt="klygo logo" src="assets/icon/klygo_icon_background_dark.png" width="300">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/klygo/"><img src="https://img.shields.io/pypi/v/klygo.svg" alt="PyPI version"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python 3.10+"></a>
  <a href="https://github.com/IchigoMazone/klygo/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <a href="https://deepwiki.com/IchigoMazone/klygo"><img src="https://img.shields.io/badge/Ask-DeepWiki-blue.svg" alt="Ask DeepWiki"></a>
  <a href="https://hub.xerj.org/contributors/IchigoMazone"><img src="https://hub.xerj.org/contributors/IchigoMazone/badge.svg" alt="XERJ Corpus Hub contributor"></a>
  <a href="https://pypistats.com/packages/klygo"><img src="https://pypistats.com/api/badges/klygo?period=month" alt="PyPI Stats"></a>
</p>

<p align="center">
  <strong>The Modular, Composable Python Toolkit for Multi-Backend Computer Vision, Object Detection, Dataset Mining, and Reproducible Experiment Reporting</strong>
</p>

<p align="center">
  Klygo bridges the divide between raw AI model inference and production Computer Vision engineering. Organized into <strong>4 cooperative layers</strong>, Klygo provides standardized detection containers, automatic affine coordinate restoration, zero-loss streaming pipelines, active dataset mining, rigorous metric evaluation, multi-seed experiment reporting, publication-ready graphics &amp; composable grids, and seamless interoperability across <strong>Ultralytics, Hugging Face, Torchvision, Keras, Detectron2, MMDetection, TensorFlow, and PaddleDetection</strong>.
</p>

---

## Table of Contents

- [Why Klygo?](#why-klygo)
- [Ecosystem & Integrated Libraries](#ecosystem--integrated-libraries)
- [Core Design Principles](#core-design-principles)
- [Architecture & Module Directory](#architecture--module-directory)
  - [Layered Dataflow](#layered-dataflow)
  - [Complete Module Directory](#complete-module-directory)
- [Installation](#installation)
  - [Core Package](#core-package)
  - [Optional Backend Extras](#optional-backend-extras)
- [Quick Start & End-to-End Workflows](#quick-start--end-to-end-workflows)
  - [1. End-to-End Inference Pipeline with Affine Coordinate Restoration](#1-end-to-end-inference-pipeline-with-affine-coordinate-restoration)
  - [2. Multi-Backend Detection & Open-Vocabulary Prompting](#2-multi-backend-detection--open-vocabulary-prompting)
  - [3. Subclassing `models.Detector` for Custom Frameworks](#3-subclassing-modelsdetector-for-custom-frameworks)
  - [4. Active Dataset Mining & Curation (`klygo.mining`)](#4-active-dataset-mining--curation-klygomining)
  - [5. Experiment Reporting & Multi-Seed Aggregation (`klygo.reports`)](#5-experiment-reporting--multi-seed-aggregation-klygoreports)
  - [6. Publication-Ready Charts & Composable Grids (`klygo.graphics`)](#6-publication-ready-charts--composable-grids-klygographics)
  - [7. Standardized Files, Archives, Configs & Tables](#7-standardized-files-archives-configs--tables)
- [Benchmark Visualizations & Performance Telemetry](#benchmark-visualizations--performance-telemetry)
  - [Executive Summary](#executive-summary)
  - [Visual Benchmark Gallery](#visual-benchmark-gallery)
- [Documentation & Interactive Tutorials](#documentation--interactive-tutorials)
- [Development, Auditing & Verification](#development-auditing--verification)
- [License](#license)

---

## Why Klygo?

Building real-world Computer Vision systems usually forces engineers and researchers to stitch together incompatible tensor conventions, hand-written letterbox/crop coordinate inversion math, fragile dataset scripts, framework-specific evaluation code, and ad-hoc plotting notebooks.

**Klygo replaces fragmented glue code with a unified, zero-loss modular toolkit:**

1. **Multi-Backend Unity (`klygo.models`)**: One `models.Detector` lifecycle supports Ultralytics YOLO/YOLO-World; Hugging Face Grounding DINO, Locate Anything and Florence-2; Torchvision and Detectron2 Faster R-CNN; MMDetection RTMDet; TensorFlow SSD; PaddleDetection PP-YOLOE+; KerasHub D-FINE/RetinaNet; KerasCV YOLOv8; and native PyTorch/Keras Tiny YOLOv2 implementations.
2. **Zero-Loss Streaming Abstraction (`klygo.media`)**: Retains **95.9% to 98.4%** of raw upstream throughput while delivering lazy zero-decode images (`LazyImage`), memory-bounded video streaming (`MediaFrames`), and asynchronous multi-worker prefetching.
3. **Automatic Coordinate Restoration (`klygo.preprocessing`)**: 134+ lazy transforms automatically record affine coordinate traces (`trace`). When a detector predicts bounding boxes on letterboxed, resized, or cropped inputs, Klygo automatically projects coordinates back to the original image space.
4. **Intelligent Dataset Mining & Curation (`klygo.mining`)**: Active dataset auditing, perceptual deduplication, rarity/confidence scoring, K-Means++ diversity clustering, and class balancing. On COCO `val2017`, `klygo.mining` achieves **+23.4% higher downstream mAP** while reducing dataset size and training time by **83.3%**.
5. **Backend-Neutral Metrics & Diagnostics (`klygo.metrics`)**: 13 composable evaluation APIs — COCO `mAP@50-95`, Precision/Recall/F1, PR curves, confusion matrices, scale breakdowns, calibration, error analysis, and IoU/threshold sweeps — running identically across every detector backend with optional CUDA/CuPy acceleration.
6. **Reproducible Experiment Reporting (`klygo.reports`)**: First-class loaders and aggregators for YOLO training logs (`results.csv`, `args.yaml`), dataset partition summaries, multi-seed `Mean ± Std` tables and epoch curves, confidence threshold calibration audits, and mining subset breakdowns.
7. **Unified Graphics & Composable Grid Layouts (`klygo.graphics`)**: Non-destructive two-pass box rendering (`draw`), adaptive display (`show`), side-by-side detection comparisons (`compare`), 300 DPI publication-ready report charts (`partitions`, `curves`, `thresholds`, `mining`, `bars`, `dataset_stats`), and heterogeneous multi-panel grids (`cell`, `compose`, `grid`, `save`).
8. **Strict Cross-Module Dogfooding**: Built-in 14-format structured data I/O (`klygo.files`), 5 archive formats (`klygo.archive`), immutable functional configuration diffs (`klygo.config`), Rich console tables (`utils.tabulate`), and standardized runtime type enforcement (`klygo.validators`).

---

## Ecosystem & Integrated Libraries

Klygo integrates across the Python Computer Vision and deep-learning ecosystem while keeping heavy AI stacks strictly opt-in via extras.

<table>
  <tr>
    <td align="center" width="120">
      <a href="https://pytorch.org/"><img src="https://cdn.simpleicons.org/pytorch/EE4C2C" width="36" height="36" alt="PyTorch"></a><br><sub>PyTorch</sub>
    </td>
    <td align="center" width="120">
      <a href="https://docs.ultralytics.com/"><img src="https://cdn.simpleicons.org/ultralytics/042AFF" width="36" height="36" alt="Ultralytics"></a><br><sub>Ultralytics</sub>
    </td>
    <td align="center" width="120">
      <a href="https://huggingface.co/"><img src="https://cdn.simpleicons.org/huggingface/FFD21E" width="36" height="36" alt="Hugging Face"></a><br><sub>Hugging Face</sub>
    </td>
    <td align="center" width="120">
      <a href="https://keras.io/"><img src="https://cdn.simpleicons.org/keras/D00000" width="36" height="36" alt="Keras 3"></a><br><sub>Keras 3</sub>
    </td>
    <td align="center" width="120">
      <a href="https://www.tensorflow.org/"><img src="https://cdn.simpleicons.org/tensorflow/FF6F00" width="36" height="36" alt="TensorFlow"></a><br><sub>TensorFlow</sub>
    </td>
    <td align="center" width="120">
      <a href="https://github.com/facebookresearch/detectron2"><img src="https://cdn.simpleicons.org/meta/0467DF" width="36" height="36" alt="Detectron2"></a><br><sub>Detectron2</sub>
    </td>
    <td align="center" width="120">
      <a href="https://github.com/open-mmlab/mmdetection"><img src="https://avatars.githubusercontent.com/u/10245193?s=80&v=4" width="36" height="36" alt="MMDetection"></a><br><sub>MMDetection</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="120">
      <a href="https://github.com/roboflow/rf-detr"><img src="https://cdn.simpleicons.org/roboflow/6706CE" width="36" height="36" alt="RF-DETR"></a><br><sub>RF-DETR</sub>
    </td>
    <td align="center" width="120">
      <a href="https://github.com/PaddlePaddle/PaddleDetection"><img src="https://cdn.simpleicons.org/paddlepaddle/2932E1" width="36" height="36" alt="PaddleDetection"></a><br><sub>PaddleDet</sub>
    </td>
    <td align="center" width="120">
      <a href="https://github.com/Deci-AI/super-gradients"><img src="https://avatars.githubusercontent.com/u/56918593?s=80&v=4" width="36" height="36" alt="SuperGradients"></a><br><sub>SuperGradients</sub>
    </td>
    <td align="center" width="120">
      <a href="https://numpy.org/"><img src="https://cdn.simpleicons.org/numpy/4DABCF" width="36" height="36" alt="NumPy"></a><br><sub>NumPy</sub>
    </td>
    <td align="center" width="120">
      <a href="https://opencv.org/"><img src="https://cdn.simpleicons.org/opencv/5C3EE8" width="36" height="36" alt="OpenCV"></a><br><sub>OpenCV</sub>
    </td>
    <td align="center" width="120">
      <a href="https://python-pillow.org/"><img src="https://avatars.githubusercontent.com/u/2036701?s=80&v=4" width="36" height="36" alt="Pillow"></a><br><sub>Pillow</sub>
    </td>
    <td align="center" width="120">
      <a href="https://matplotlib.org/"><img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/matplotlib/matplotlib-original.svg" width="36" height="36" alt="Matplotlib"></a><br><sub>Matplotlib</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="120">
      <a href="https://cupy.dev/"><img src="https://avatars.githubusercontent.com/u/23187665?s=80&v=4" width="36" height="36" alt="CuPy"></a><br><sub>CuPy</sub>
    </td>
    <td align="center" width="120">
      <a href="https://docs.pydantic.dev/"><img src="https://cdn.simpleicons.org/pydantic/E92063" width="36" height="36" alt="Pydantic"></a><br><sub>Pydantic</sub>
    </td>
    <td align="center" width="120">
      <a href="https://github.com/Textualize/rich"><img src="https://avatars.githubusercontent.com/u/93378883?s=80&v=4" width="36" height="36" alt="Rich"></a><br><sub>Rich</sub>
    </td>
    <td align="center" width="120">
      <a href="https://pyyaml.org/"><img src="https://cdn.simpleicons.org/yaml/CB171E" width="36" height="36" alt="PyYAML"></a><br><sub>PyYAML</sub>
    </td>
    <td align="center" width="120">
      <a href="https://tomlkit.readthedocs.io/"><img src="https://cdn.simpleicons.org/toml/9C4121" width="36" height="36" alt="TOMLKit"></a><br><sub>TOMLKit</sub>
    </td>
    <td align="center" width="120">
      <a href="https://tqdm.github.io/"><img src="https://avatars.githubusercontent.com/u/12731565?s=80&v=4" width="36" height="36" alt="tqdm"></a><br><sub>tqdm</sub>
    </td>
    <td align="center" width="120">
      <a href="https://py7zr.readthedocs.io/"><img src="https://cdn.simpleicons.org/7zip/64748B" width="36" height="36" alt="py7zr"></a><br><sub>py7zr</sub>
    </td>
  </tr>
</table>

Also integrated: `torchvision` · `transformers` · `accelerate` · `peft` · `timm` · `keras-hub` · `keras-cv` · `python-box` · `decord` · `lmdb` · `rarfile`.

---

## Core Design Principles

- **High-Level Public Facades**: Always import directly from top-level `klygo` (`from klygo import datasets, graphics, media, metrics, mining, models, postprocessing, preprocessing, reports, utils`).
- **Composable Pipelines**: Every stage — `preprocessing.compose`, `postprocessing.compose`, `metrics.compose`, and `graphics.compose` — follows a consistent, immutable composition pattern.
- **Explicit Result Editing**: Rendering preserves caller-owned pixels. Detection methods such as `keep()` and `transform()` edit results in place; use `detections.copy()` before editing when the original result must be retained.
- **Format-Explicit Loaders**: Dataset and training-log readers (`datasets.load`, `reports.load`, `reports.aggregate_runs`, `reports.partition_summary`, `graphics.dataset_stats`) explicitly expose `format="yolo"` and raise clear `TypeError` / `ValueError` diagnostics on invalid inputs.
- **Lightweight Core, Optional Heavy Extras**: Core Klygo installs cleanly with minimal dependencies; PyTorch, Ultralytics, Transformers, Torchvision, KerasHub, CuPy, 7z, and RAR are opt-in extras.

---

## Architecture & Module Directory

### Layered Dataflow

Klygo is organized into four cooperative layers supported by a shared foundation:

```mermaid
flowchart TD
    subgraph L1["1. Storage, Config, Datasets & Mining"]
        direction TB
        files["klygo.files — 43 filesystem helpers & 14 structured data formats"]
        archive["klygo.archive — Multi-format archive engine (ZIP, TAR, GZip, 7z, RAR)"]
        config["klygo.config — Immutable diff, merge, env & stateful Config"]
        datasets["klygo.datasets — Convert, load, partition, split, merge & remap YOLO datasets"]
        mining["klygo.mining — Perceptual dedup, confidence/diversity selection & balancing"]
    end

    subgraph L2["2. Media & Preprocessing"]
        direction TB
        media["klygo.media — LazyImage (zero-decode), MediaFrames & VideoReader"]
        prep["klygo.preprocessing — 134+ lazy transforms with Affine Trace"]
    end

    subgraph L3["3. Multi-Backend AI Models"]
        direction TB
        detector["klygo.models.Detector — Unified inference lifecycle, warmup & benchmark"]
        subgraph Backends["Native Model Wrappers"]
            direction LR
            ultra["Ultralytics YOLO (v8, v11, World v2)"]
            hf["Hugging Face (Grounding DINO, Locate Anything, Florence-2)"]
            torch["Torchvision / Detectron2 (Faster R-CNN)"]
            keras["KerasHub / KerasCV (D-FINE, RetinaNet, YOLOv8)"]
            extra["MMDetection, TensorFlow, PaddleDetection & native Torch/Keras"]
        end
        detector --> Backends
    end

    subgraph L4["4. Outputs, Postprocessing, Metrics, Reports & Graphics"]
        direction TB
        outputs["klygo.models.detection.results — Box, Detection, Detections, DetectionGroup"]
        post["klygo.postprocessing — Composable NMS, clipping, threshold & top-k"]
        metrics["klygo.metrics — COCO mAP@50-95, PR curves, sweeps & error analysis"]
        reports["klygo.reports — Run logs, multi-seed Mean ± Std, threshold & mining audits"]
        graphics["klygo.graphics — draw, show, compare, grids (cell/compose/grid) & charts"]
    end

    subgraph Foundation["Shared Foundation"]
        direction LR
        utils["klygo.utils — Mapping helpers, human_size, tabulate & ProgressBar"]
        validators["klygo.validators — Runtime type & count validation"]
    end

    L1 ==>|Datasets & Media Paths| L2
    L2 ==>|Preprocessed Tensors| L3
    L2 -.->|Affine Trace Inversion Matrix| L4
    L3 ==>|Standardized Detections| L4
    Foundation -.-> L1
    Foundation -.-> L2
    Foundation -.-> L3
    Foundation -.-> L4
```

### Complete Module Directory

| Layer | Module | Import | Primary Responsibility | Documentation |
| :--- | :--- | :--- | :--- | :--- |
| **Storage & I/O** | `files` | `from klygo import files` | 43 filesystem helpers, checksums, downloads, and 14 structured data formats (JSON, YAML, TOML, CSV, etc.) | [Guide](docs/files/README.md) |
| **Storage & I/O** | `archive` | `from klygo import archive` | Create, inspect, extract, search, convert, split, and merge ZIP, TAR, GZip, 7z, and RAR archives | [Guide](docs/archive/README.md) |
| **Config** | `config` | `from klygo import config, Config` | Immutable functional config helpers (`load`, `get`, `set`, `merge`, `diff`, `from_env`) & stateful `Config` | [Guide](docs/config/README.md) |
| **Datasets** | `datasets` | `from klygo import datasets` | Convert, load, inspect, partition, unpartition, stratify/split, merge, and remap YOLO datasets | [Guide](docs/datasets/README.md) |
| **Mining** | `mining` | `from klygo import mining` | Audit dataset stats, perceptual deduplication, rarity/confidence/diversity selection, clustering, and balancing | [Guide](docs/mining/README.md) |
| **Media** | `media` | `from klygo import media` | Lazy image loading (`LazyImage`), unified indexed/streaming frames (`MediaFrames`), and `VideoReader` | [Guide](docs/media/README.md) |
| **Preprocessing** | `preprocessing` | `from klygo import preprocessing as p` | 134+ lazy transforms, image quality metrics/predicates, and automatic coordinate restoration (`trace`) | [Guide](docs/preprocessing/README.md) |
| **Models** | `models` | `from klygo import models` | 3-tier model hierarchy (`BaseModel`, `Detector`), schema builders, warmup, and multi-backend `load` | [Guide](docs/models/README.md) |
| **Outputs** | `results` | `from klygo.models.detection import results` | Standardized detection containers (`Box`, `Detection`, `Detections`, `DetectionGroup`) & `build_detections` | [Guide](docs/outputs/README.md) |
| **Postprocessing** | `postprocessing` | `from klygo import postprocessing as post` | Composable and direct box operations (`nms`, `threshold`, `clip`, `box_iou`, `top`) | [Guide](docs/postprocessing/README.md) |
| **Metrics** | `metrics` | `from klygo import metrics` | 13 detection evaluation tools (COCO mAP, Precision/Recall/F1, PR curves, confusion matrix, sweeps, error analysis) | [Guide](docs/metrics/README.md) |
| **Reports** | `reports` | `from klygo import reports` | Load training logs (`load`), `partition_summary`, multi-seed `aggregate_runs`, `threshold_audit`, `mining_breakdown` | [Guide](docs/reports/README.md) |
| **Graphics** | `graphics` | `from klygo import graphics` | Non-destructive rendering (`draw`, `show`, `compare`, `save`), grids (`cell`, `compose`, `grid`), and charts (`dataset_stats`, `partitions`, `curves`, `thresholds`, `mining`, `bars`) | [Guide](docs/graphics/README.md) |
| **Foundation** | `utils` | `from klygo import utils` | Mapping helpers (`exclude_keys`, `invert`), `human_size`, Rich table rendering (`tabulate`), and `ProgressBar` | [Guide](docs/utils/README.md) |
| **Foundation** | `validators` | `from klygo import validators` | Standardized runtime type and count verification (`validate_type`) raising consistent `TypeError` messages | [Guide](docs/validators/README.md) |

---

## Installation

Klygo requires **Python >= 3.10**. Core installation is lightweight; deep-learning frameworks and specialized archive backends are installed as optional extras.

### Core Package

```bash
# Using pip
pip install klygo

# Using uv
uv add klygo
uv pip install klygo
```

### Optional Backend Extras

Install only the frameworks and capabilities your workflow needs:

| Target Capability | `pip` Command | `uv add` Command | `uv pip` Command |
| :--- | :--- | :--- | :--- |
| **Ultralytics** (`YOLOv8`, `YOLO11`, `YOLO-World`) | `pip install "klygo[ultralytics]"` | `uv add "klygo[ultralytics]"` | `uv pip install "klygo[ultralytics]"` |
| **Hugging Face** (`Grounding DINO`, `Transformers`) | `pip install "klygo[transformers]"` | `uv add "klygo[transformers]"` | `uv pip install "klygo[transformers]"` |
| **Torchvision** (`Faster R-CNN`) | `pip install "klygo[torchvision]"` | `uv add "klygo[torchvision]"` | `uv pip install "klygo[torchvision]"` |
| **KerasHub** (`D-FINE`, `RetinaNet`) | `pip install "klygo[keras-hub]"` | `uv add "klygo[keras-hub]"` | `uv pip install "klygo[keras-hub]"` |
| **Common Detection Backends** | `pip install "klygo[models]"` | `uv add "klygo[models]"` | `uv pip install "klygo[models]"` |
| **PyTorch + Torchvision Transforms** | `pip install "klygo[torch]"` | `uv add "klygo[torch]"` | `uv pip install "klygo[torch]"` |
| **KerasCV** (`YOLOv8-M Pascal VOC`) | `pip install "klygo[keras-cv]"` | `uv add "klygo[keras-cv]"` | `uv pip install "klygo[keras-cv]"` |
| **Native Keras** (`Tiny YOLOv2`) | `pip install "klygo[keras]"` | `uv add "klygo[keras]"` | `uv pip install "klygo[keras]"` |
| **Florence-2** | `pip install "klygo[florence2]"` | `uv add "klygo[florence2]"` | `uv pip install "klygo[florence2]"` |
| **Locate Anything** (pinned dependencies) | `pip install "klygo[locate-anything]"` | `uv add "klygo[locate-anything]"` | `uv pip install "klygo[locate-anything]"` |
| **RF-DETR** (Roboflow detection variants) | `pip install "klygo[rfdetr]"` | `uv add "klygo[rfdetr]"` | `uv pip install "klygo[rfdetr]"` |
| **CuPy CUDA Acceleration (Metrics / Outputs)** | `pip install "klygo[gpu-outputs]"` | `uv add "klygo[gpu-outputs]"` | `uv pip install "klygo[gpu-outputs]"` |
| **7z Archive Support** | `pip install "klygo[py7zr]"` | `uv add "klygo[py7zr]"` | `uv pip install "klygo[py7zr]"` |
| **RAR Archive Support** | `pip install "klygo[rarfile]"` | `uv add "klygo[rarfile]"` | `uv pip install "klygo[rarfile]"` |

`klygo[models]` does not include every optional backend. Detectron2, MMDetection,
TensorFlow and PaddleDetection need their upstream runtimes; follow the
[backend installation guide](docs/models/execution/additional-backends.md).
For built-in Keras detectors, set `os.environ["KERAS_BACKEND"]` to `"torch"`
or `"tensorflow"` before importing Keras. Install TensorFlow separately when
selecting that backend; the Keras extras include Torch.

---

## Quick Start & End-to-End Workflows

### 1. End-to-End Inference Pipeline with Affine Coordinate Restoration

Load an image lazily, letterbox it with automatic affine trace tracking, run detector prediction, apply a composable postprocessing pipeline, and render non-destructively with `klygo.graphics`:

```python
from klygo import graphics, media, models, postprocessing, preprocessing

# 1. Load lazy image (zero decoding until pixels are accessed)
img = media.load("street.jpg", verbose=False)

# 2. Apply coordinate-tracked preprocessing
transform = preprocessing.compose(
    preprocessing.letterbox((640, 640)),
    preprocessing.autocontrast(),
)
processed = transform(img)

# 3. Run multi-backend detector (automatically restores coordinates via affine trace)
detector = models.load("ultralytics/yolo11n", threshold=0.35)
detections = detector.predict(processed)

# 4. Apply backend-neutral postprocessing pipeline
clean_pipeline = postprocessing.compose(
    postprocessing.clip(),
    postprocessing.nms(iou=0.5),
    postprocessing.top(20),
)
cleaned = detections.copy().transform(clean_pipeline)

# 5. Non-destructive box rendering and save
annotated = graphics.draw(img, cleaned[0])
media.save(annotated, "artifacts/annotated_street.jpg", overwrite=True, verbose=False)
```

### 2. Multi-Backend Detection & Open-Vocabulary Prompting

Use the same managed prediction interface across the registered model families:

```python
from klygo import models

# Ultralytics YOLOv8 / YOLO11 (supports streaming video)
yolo = models.load("ultralytics/yolo11n")
stream_preds = yolo.predict("traffic.mp4", stream=True)

# Open-Vocabulary YOLO-World v2 (dynamic text prompting)
yolo_world = models.load("ultralytics/yolov8s-worldv2")
world_preds = yolo_world.predict("crowd.jpg", prompt=["helmet", "safety vest", "backpack"])

# Hugging Face Grounding DINO (zero-shot text-guided detection)
dino = models.load("huggingface/grounding-dino-tiny")
dino_preds = dino.predict("kitchen.jpg", prompt=["ceramic mug", "wooden cutting board"])

# Torchvision Faster R-CNN (two-stage detector)
rcnn = models.load("torchvision/faster-rcnn-mobilenet-v3-large-fpn")
rcnn_preds = rcnn.predict("shelf.jpg", threshold=0.5)
```

#### Registered models

| Family | Representative `models.load()` name |
| --- | --- |
| Ultralytics YOLO | `ultralytics/yolo11n` (also YOLOv8, YOLO26, and RT-DETR `rtdetr-l`/`rtdetr-x` variants) |
| Ultralytics YOLO-World | `ultralytics/yolov8s-worldv2` |
| Hugging Face DETR | `huggingface/detr-resnet-50` (also ResNet-101 and DC5 variants) |
| Hugging Face Grounding DINO | `huggingface/grounding-dino-tiny` |
| Hugging Face Locate Anything | `huggingface/locate-anything-3b` |
| Hugging Face Florence-2 | `huggingface/florence-2-base` (also `huggingface/florence-2-large`) |
| Torchvision Faster R-CNN | `torchvision/faster-rcnn-mobilenet-v3-large-fpn` (also `mobilenet-v3-large-320-fpn`, `resnet50-fpn-v2`) |
| Detectron2 Faster R-CNN | `detectron2/faster-rcnn-r50-fpn` (also `r101-fpn`, `x101-fpn`) |
| MMDetection RTMDet | `mmdet/rtmdet-tiny` (also `rtmdet-s`, `rtmdet-m`, `rtmdet-l`, `rtmdet-x`) |
| TensorFlow SSD MobileNet | `tensorflow/ssd-mobilenet-v2-320-coco` (also `fpnlite-320`, `fpnlite-640`, `v1-fpn-640`) |
| PaddleDetection PP-YOLOE+ | `paddledetection/ppyoloe-plus-s-coco` (also `-m-coco`, `-l-coco`, `-x-coco`) |
| KerasHub D-FINE | `keras-hub/dfine-nano-coco` (also `small`, `medium`, `large`, `xlarge`) |
| KerasHub RetinaNet | `keras-hub/retinanet-resnet50-fpn-coco` (also `retinanet-resnet50-fpn-v2-coco`) |
| KerasCV YOLOv8 | `keras-cv/yolo-v8-m-pascalvoc` |
| SuperGradients YOLO-NAS | `super-gradients/yolo-nas-s` (also `-m`, `-l`) |
| Roboflow RF-DETR | `rfdetr/nano` (also `rfdetr/base`, `rfdetr/small`, `rfdetr/medium`, `rfdetr/large`) |
| Native PyTorch Tiny YOLOv2 | `torch/tiny-yolov2-voc` |
| Native Keras Tiny YOLOv2 | `keras/tiny-yolov2-voc` |

The native Tiny YOLOv2 entries build random weights by default and require
compatible trained checkpoints for useful predictions. Locate Anything requires
CUDA and its pinned dependency extra. See [adding and loading additional models](docs/models/adding-models.md),
the [additional backend setup](docs/models/execution/additional-backends.md),
[VLM setup](docs/models/locate-anything.md), and
[native architecture guide](docs/models/execution/native-architectures.md).

#### Prompt vocabulary, native output and filtering

```python
from klygo import models

yolo = models.load("ultralytics/yolo11n")
results = yolo.predict("street.jpg", prompt=" CAR . TRAFFIC LIGHT . ")
assert yolo.names[2] == "car" and yolo.names[9] == "traffic light"
# yolo.names retains the complete native class vocabulary.
selected = results.copy().keep(["car"])

native = yolo.predict("street.jpg", native=True)  # Shared Media pipeline, backend payload.
raw = yolo.predict("street.jpg", raw=True)  # Exact source goes to forward; YOLO accepts paths.

dino = models.load("huggingface/grounding-dino-tiny")
results = dino.predict("street.jpg", prompt=[" CAT . ", "cat", "DOG"])
assert dino.names == {0: "cat", 1: "dog"}
```

Label hooks remove surrounding whitespace and trailing periods. Class matching is
case-insensitive by default; spaces within labels such as `traffic light` remain.
Fixed-vocabulary models keep original class IDs; open-vocabulary models number
prompt labels from zero. Labels discovered only in results do not update
`model.names`. Omitted prompts reuse the previous selection; explicit None restores
an optional default vocabulary, while models requiring a prompt reject None.

`native=True` shares Managed's Media, batching and streaming pipeline, returning
one untouched forward payload per batch. `raw=True` passes the exact source to
`forward(native=True)` without base preparation; its input and output hooks still
run. Supported Raw source types depend on the wrapper. Managed returns `Detections`.
See [mode contracts and migration](docs/models/inference-modes.md).
Output hooks only convert results. Thresholds and NMS supported by a native
postprocessor stay there; additional filtering is explicit on the detections.

#### Externally configured KerasCV preprocessing

```python
import os
os.environ["KERAS_BACKEND"] = "torch"  # Set before importing Keras.

import keras
from klygo.models.detection.hooks import KerasImageTransform

image_size = (640, 640)
processor = keras.Sequential([
    keras.layers.Resizing(*image_size, data_format="channels_last"),
])
transform = KerasImageTransform(image_size=image_size, processor=processor)
```

The KerasCV wrapper configures this processor outside the transform hook and
passes it through `processor=`. The hook exposes resize geometry for coordinate
restoration. See the [KerasCV guide](docs/models/execution/additional-backends.md#kerashub-retinanet-and-kerascv-yolov8).

The self-built Tiny YOLOv2 wrappers use the same explicit processor pattern.
Torch uses `torchvision.transforms.v2.Compose` with `ToImage`, `ToDtype` and
`Resize`; `klygo[torch]` includes Torchvision for this preprocessing.
`TorchImageBatchTransform` retains Torch tensors, while `KerasImageBatchTransform`
retains Keras engine tensors and also accepts `tf.keras` pipelines with the
TensorFlow engine. KerasHub exposes its native `preprocess_samples` through a
transform hook. TensorFlow exposes `TFDetectionTransform(processor=...)` for
external `tf.keras.Sequential` pipelines. Fixed-shape TF signatures get an
explicit `tf.keras.layers.Resizing` pipeline; dynamic SSD signatures retain
graph-owned resizing and normalization.
See [native architecture preprocessing](docs/models/execution/native-architectures.md).

### 3. Subclassing `models.Detector` for Custom Frameworks

Use a registered model when its adapter already covers the architecture. For an
unsupported PyTorch detector, supply a trained module accepting a list of CHW
tensors in [0, 1] and returning a list of dictionaries with `boxes`, `scores` and
integer `labels`. Pass its image transform or native Compose as `processor`:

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

`predict()` supplies batching, streams, prompt persistence and coordinate
restoration. The wrapper owns native inference; hooks prepare prompts, inputs
and standardized outputs. Native mode returns the raw object unchanged. See
[custom detector contracts](docs/models/README.md#4-custom-detectors-with-hooks)
and the [configuration schema API](docs/models/api/configure.md).

### 4. Active Dataset Mining & Curation (`klygo.mining`)

Audit dataset health, remove near-duplicate frames, curate high-value subsets by confidence or K-Means++ visual diversity, and balance rare classes:

```python
from klygo import datasets, mining

# 1. Load YOLO dataset and inspect imbalance
samples = datasets.load("artifacts/raw_dataset", format="yolo", verbose=False)
stats = mining.stats(samples)
print(f"Images: {stats.images} | Boxes: {stats.boxes} | Imbalance: {stats.imbalance_ratio:.2f}")

# 2. Perceptual deduplication (keep highest visual quality representative)
deduped = mining.deduplicate(samples, threshold=0.92, keep="best")

# 3. Select diverse or high-confidence subsets under a fixed budget
diverse_250 = mining.select(deduped, method="diversity", limit=250, seed=42)
confident_250 = mining.select(deduped, method="confidence", limit=250)

# 4. Balance long-tail classes and export curated dataset
curated = mining.balance(deduped, target="median", count_by="images", seed=42)
delta = mining.compare(samples, curated)
curated.export("artifacts/curated_dataset", overwrite=True)
```

### 5. Experiment Reporting & Multi-Seed Aggregation (`klygo.reports`)

Turn multi-seed YOLO runs, dataset partitions, threshold calibration sweeps, and mining subsets into clean, structured tables ready for `utils.tabulate` and `files.save`:

```python
from klygo import files, reports, utils

# 1. Summarize dataset partitions / splits
split_rows = reports.partition_summary("artifacts/dataset_splits", format="yolo")
utils.tabulate(split_rows, title="Dataset Partition Summary")

# 2. Aggregate multi-seed training runs (Mean ± Std, per-seed table, epoch curves, and deltas)
agg = reports.aggregate_runs(
    {
        "S1 (Baseline)": ["runs/S1_seed42", "runs/S1_seed100", "runs/S1_seed2024"],
        "S4 (Confidence)": ["runs/S4_seed42", "runs/S4_seed100", "runs/S4_seed2024"],
    },
    format="yolo",
    best="auto",
    compare_pair=("S4 (Confidence)", "S1 (Baseline)"),
)
utils.tabulate(agg["table"], title="Validation Summary (Mean ± Std)")
utils.tabulate(agg["per_seed"], title="Per-Seed Validation Results")
print("S4 - S1 delta:", agg["delta"])

# 3. Calibrate confidence threshold T* and verify on an independent confirmation set
audit = reports.threshold_audit(
    pred_calib,
    target_calib,
    thresholds=[round(0.30 + 0.05 * i, 2) for i in range(14)],
    pred_confirm=pred_confirm,
    target_confirm=target_confirm,
)
utils.tabulate(audit["rows"], title=f"Threshold Calibration (T* = {audit['best_threshold']})")

# 4. Summarize positive/background split and confidence across mining strategies
mining_rows = reports.mining_breakdown({
    "S3 (Random)": s3_subset,
    "S4 (Confidence)": s4_subset,
    "S5 (Diversity)": s5_subset,
    "S6 (Clustering)": s6_subset,
})
utils.tabulate(mining_rows, title="Mining Strategy Breakdown")
files.save("artifacts/mining_summary.json", mining_rows, overwrite=True, verbose=False)
```

### 6. Publication-Ready Charts & Composable Grids (`klygo.graphics`)

Connect `klygo.reports` outputs directly to 300 DPI single-panel charts and compose heterogeneous panels (images, `Detection` frames, and Matplotlib `Figure` objects) into publication grids:

```python
from klygo import graphics

# 1. Single-panel report charts (return Figure objects for multi-panel composition)
fig_box = graphics.curves(agg, metric="box_loss", split="train", show=False, return_figure=True)
fig_cls = graphics.curves(agg, metric="cls_loss", split="train", show=False, return_figure=True)
fig_map = graphics.curves(agg, metric="mAP50-95", show=False, return_figure=True)

# 2. Compose heterogeneous cells into a publication-ready 1x3 grid at 300 DPI
cells = graphics.compose([
    graphics.cell(fig_box, title="(a) Train Box Loss"),
    graphics.cell(fig_cls, title="(b) Train Cls Loss"),
    graphics.cell(fig_map, title="(c) Val mAP@50-95"),
])
graphics.grid(
    cells,
    rows=1,
    cols=3,
    title="Training Convergence (Mean ± Std across 3 seeds)",
    save_path="artifacts/convergence_grid.png",
    show=False,
)

# 3. Additional report charts & side-by-side Detection comparisons
graphics.partitions(split_rows, save_path="artifacts/partitions.png", show=False)
graphics.thresholds(audit, kind="curves", save_path="artifacts/threshold_pr.png", show=False)
graphics.mining(mining_rows, kind="counts", save_path="artifacts/mining_counts.png", show=False)
graphics.bars(agg["table"], metrics=("mAP50-95", "mAP50"), save_path="artifacts/benchmark_bars.png", show=False)
graphics.compare(gt_frame, pred_frame, titles=("Ground Truth", "Prediction"), mode="save", output_path="artifacts/compare.png", overwrite=True)
```

### 7. Standardized Files, Archives, Configs & Tables

Zero raw `pathlib`, `os.path`, `shutil`, `json`, or `zipfile` boilerplate across application workflows:

```python
from klygo import archive, config, files, utils

# Path and directory helpers
work_dir = files.path("artifacts/pipeline_output")
files.mkdir(work_dir)

# Automatic 14-format structured data I/O (YAML, JSON, TOML, CSV, INI, XML, ...)
cfg_path = files.join(work_dir, "runtime.yaml")
files.save(cfg_path, {"detector": {"threshold": 0.45, "iou": 0.5}}, overwrite=True, verbose=False)

cfg = config.load(cfg_path, verbose=False)
cfg = config.set(cfg, "detector.batch_size", 16)
utils.tabulate(cfg.to_dict()["detector"], title="Detector Config", key_header="Parameter", value_header="Value")

# Multi-format archive engine (ZIP, TAR, GZip, 7z, RAR)
archive.compress(work_dir, "artifacts/backup.zip", overwrite=True, verbose=False)
archive.extract("artifacts/backup.zip", output_dir="artifacts/restored", overwrite=True, verbose=False)
```

---

## Benchmark Visualizations & Performance Telemetry

All performance metrics and charts are generated **100% directly from verified scientific benchmark suites** across **NVIDIA L4 24GB (Ada Lovelace)**, **COCO val2017** (`val2017_yolo`, 5,000 images, 35k annotations), and **1080p H.264** video streams.

### Executive Summary

| Category | Key Metric / Result | Official Source | Reference Chart |
| :--- | :--- | :--- | :--- |
| **Model Throughput** | Up to **98.8 FPS** (`yolo`, float32/float16) & **84.2 FPS** (`yolo11`) across raw, native, and managed modes on NVIDIA L4 | [`performance/colab_l4_val2017`](benchmarks/results/performance/colab_l4_val2017_2026_11_15/REPORT.md) | [01_model_fps_throughput.png](analyzt/01_model_fps_throughput.png) |
| **Batch & Worker Scaling** | Throughput scales up to **220+ FPS** with batch size 16 and multi-worker prefetch | [`performance/colab_l4_val2017`](benchmarks/results/performance/colab_l4_val2017_2026_11_15/REPORT.md) | [02_scaling_batch_workers.png](analyzt/02_scaling_batch_workers.png) |
| **Model Cold-Load** | Lightweight YOLO weights load in **~0.10s**; large foundation models load in **2–4s** | [`performance/colab_l4_val2017`](benchmarks/results/performance/colab_l4_val2017_2026_11_15/REPORT.md) | [03_model_load_latency.png](analyzt/03_model_load_latency.png) |
| **1080p Video Streaming** | Steady **65–90 FPS** sustained on full HD video across YOLO detectors | [`video/colab_l4_aisle_480f_1080p`](benchmarks/results/video/colab_l4_aisle_480f_1080p_2026_11_16/REPORT.md) | [04_video_stream_throughput.png](analyzt/04_video_stream_throughput.png) |
| **Streaming Latency (TTFF)** | Klygo prefetch delivers first frame in **<100 ms**, eliminating multi-second raw decode blocks | [`video/colab_l4_aisle_480f_1080p`](benchmarks/results/video/colab_l4_aisle_480f_1080p_2026_11_16/REPORT.md) | [05_video_first_frame_latency_ttff.png](analyzt/05_video_first_frame_latency_ttff.png) |
| **Multi-Model Accuracy** | Grounding DINO Base achieves **0.665 mAP@50**; YOLO26 achieves **0.510 mAP@50** on COCO val2017 | [`metrics/colab_l4_val2017`](benchmarks/results/metrics/colab_l4_val2017_2026_11_17/REPORT.md) | [06_detection_accuracy_map_leaderboard.png](analyzt/06_detection_accuracy_map_leaderboard.png) |
| **Object Scale Breakdown** | Precision breakdown across Small (<32² px), Medium (32²–96² px), and Large (>96² px) targets | [`metrics/colab_l4_val2017`](benchmarks/results/metrics/colab_l4_val2017_2026_11_17/REPORT.md) | [07_object_scale_breakdown.png](analyzt/07_object_scale_breakdown.png) |
| **Diagnostic Calibration** | Detailed quantification of localization error, classification error, and false negatives | [`metrics/colab_l4_val2017`](benchmarks/results/metrics/colab_l4_val2017_2026_11_17/REPORT.md) | [08_error_diagnostics_breakdown.png](analyzt/08_error_diagnostics_breakdown.png) |
| **Curation Downstream mAP** | Curated subsets match full dataset training accuracy with 50%+ fewer frames | [`mining/colab_l4_val2017`](benchmarks/results/mining/colab_l4_val2017_2026_11_17/REPORT.md) | [09_mining_curation_downstream_map.png](analyzt/09_mining_curation_downstream_map.png) |
| **Curation Precision & Recall** | Optimal operating points between precision-focused and recall-focused data pruning | [`mining/colab_l4_val2017`](benchmarks/results/mining/colab_l4_val2017_2026_11_17/REPORT.md) | [10_mining_f1_precision_recall.png](analyzt/10_mining_f1_precision_recall.png) |
| **Coverage & Diversity** | 100% rare-tail class retention with high cluster diversity | [`mining/colab_l4_val2017`](benchmarks/results/mining/colab_l4_val2017_2026_11_17/REPORT.md) | [11_mining_coverage_and_diversity.png](analyzt/11_mining_coverage_and_diversity.png) |
| **GPU Acceleration (CUDA/CuPy)** | Vectorized CuPy operations deliver major speedups over CPU for metrics and box matching | [`performance/colab_l4_val2017`](benchmarks/results/performance/colab_l4_val2017_2026_11_15/REPORT.md) | [12_gpu_acceleration_metrics_cuda_vs_cpu.png](analyzt/12_gpu_acceleration_metrics_cuda_vs_cpu.png) |

### Visual Benchmark Gallery

| Multi-Model Inference Throughput (FPS) | Batch & Multi-Worker Throughput Scaling |
| :---: | :---: |
| ![Throughput](analyzt/01_model_fps_throughput.png) | ![Scaling](analyzt/02_scaling_batch_workers.png) |

| End-to-End 1080p Video Streaming FPS | Time-To-First-Frame (TTFF) Streaming Latency |
| :---: | :---: |
| ![Video Streaming Throughput](analyzt/04_video_stream_throughput.png) | ![Video TTFF Latency](analyzt/05_video_first_frame_latency_ttff.png) |

| Detection & Localization Accuracy Leaderboard | Object Scale Breakdown (Small / Medium / Large AP) |
| :---: | :---: |
| ![Detection Accuracy Leaderboard](analyzt/06_detection_accuracy_map_leaderboard.png) | ![Object Scale Breakdown](analyzt/07_object_scale_breakdown.png) |

| Mining Downstream Training Accuracy (mAP@50-95) | Mining Precision, Recall & F1 Trade-offs |
| :---: | :---: |
| ![Mining Downstream Accuracy](analyzt/09_mining_curation_downstream_map.png) | ![Mining Precision Recall](analyzt/10_mining_f1_precision_recall.png) |

For the complete scientific benchmark reports and reproduction scripts, see [Benchmark Analysis Report](analyzt/README.md).

---

## Documentation & Interactive Tutorials

Every Klygo module provides reference API documentation, standalone runnable examples, and interactive Google Colab tutorial notebooks:

| Module | Reference Documentation | Runnable Examples | Tutorial Notebooks |
| :--- | :--- | :--- | :--- |
| `klygo.files` | [`docs/files/README.md`](docs/files/README.md) | `examples/files/` | [`tutorials/files/`](tutorials/files/) |
| `klygo.archive` | [`docs/archive/README.md`](docs/archive/README.md) | `examples/archive/` | [`tutorials/archive/`](tutorials/archive/) |
| `klygo.config` | [`docs/config/README.md`](docs/config/README.md) | `examples/config/` | [`tutorials/config/`](tutorials/config/) |
| `klygo.datasets` | [`docs/datasets/README.md`](docs/datasets/README.md) | `examples/datasets/` | [`tutorials/datasets/`](tutorials/datasets/) |
| `klygo.mining` | [`docs/mining/README.md`](docs/mining/README.md) | `examples/mining/` | [`tutorials/mining/`](tutorials/mining/) |
| `klygo.media` | [`docs/media/README.md`](docs/media/README.md) | `examples/media/` | [`tutorials/media/`](tutorials/media/) |
| `klygo.preprocessing` | [`docs/preprocessing/README.md`](docs/preprocessing/README.md) | `examples/preprocessing/` | [`tutorials/preprocessing/`](tutorials/preprocessing/) |
| `klygo.models` | [`docs/models/README.md`](docs/models/README.md) | `examples/models/` | [`tutorials/models/`](tutorials/models/) |
| `klygo.models.detection.results` | [`docs/outputs/README.md`](docs/outputs/README.md) | `examples/outputs/` | [`tutorials/outputs/`](tutorials/outputs/) |
| `klygo.postprocessing` | [`docs/postprocessing/README.md`](docs/postprocessing/README.md) | `examples/postprocessing/` | [`tutorials/postprocessing/`](tutorials/postprocessing/) |
| `klygo.metrics` | [`docs/metrics/README.md`](docs/metrics/README.md) | `examples/metrics/` | [`tutorials/metrics/`](tutorials/metrics/) |
| `klygo.reports` | [`docs/reports/README.md`](docs/reports/README.md) | `examples/reports/` | [`tutorials/reports/`](tutorials/reports/) |
| `klygo.graphics` | [`docs/graphics/README.md`](docs/graphics/README.md) | `examples/graphics/` | [`tutorials/graphics/`](tutorials/graphics/) |
| `klygo.utils` | [`docs/utils/README.md`](docs/utils/README.md) | `examples/utils/` | [`tutorials/utils/`](tutorials/utils/) |
| `klygo.validators` | [`docs/validators/README.md`](docs/validators/README.md) | `examples/validators/` | [`tutorials/validators/`](tutorials/validators/) |

Explore the [Full Documentation Sitemap](docs/README.md), [API Levels Guide](docs/API_LEVELS.md), and [Integration Guides](docs/integration/README.md).

---

## Development, Auditing & Verification

### Running the Full Standard-Library Test Suite

```bash
python -m unittest discover -s test -t . -p "test*.py"
```

### Auditing Public APIs, Documentation, and Tutorials

Validate exported symbols, NumPy docstrings, standalone examples, cross-module dogfooding rules, relative links, and tutorial notebook alignment across all modules:

```bash
python .agents/skills/klygo-module-guides/scripts/audit_public_api.py --all
```

### Running Focused Module Tests

```bash
python -m unittest test.reports.test_reports test.graphics.test_graphics test.graphics.test_compare_images test.graphics.test_layout_and_charts -v
```

### Regenerating Official Benchmark Charts

Regenerate all publication-quality benchmark charts directly from raw telemetry:

```bash
python analyzt/generate_charts.py
```

---

## License

Klygo is released under the [MIT License](LICENSE).

The [native training guide](docs/training/README.md) covers all 13 backend groups, dataset requirements, resume, checkpoint folders and report loading.

Native training run directories can be loaded with `models.load("mmdet/rtmdet-tiny", weights="artifacts/runs/rtmdet-demo")`; see [checkpoint directory resolution](docs/models/api/load.md#load-a-native-run-directory).

## Instance ownership

One active inference session per detector instance. Each inference thread owns
its instances; finish or close streams before reusing an instance. See the
[concurrency contract](docs/models/thread-safety.md) for native limitations, shared resources,
benchmark seed behavior and validation status.

### Native Torch training

`from klygo import training` exposes `training.torch.train(model, train_loader,
optimizer, ...)` for single-optimizer supervised Torch workloads. Custom steps
supply losses and full-loader metrics. It preserves native checkpoint/report
formats and optional TensorBoard. See [the complete API](docs/training/api/train.md)
and [backend recipes](docs/training/README.md).
