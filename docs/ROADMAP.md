# Klygo Engineering Roadmap

This document captures the current verified baseline of **Klygo** (`klygo-dev/klygo`) and the three remaining engineering pillars required to close the full end-to-end Computer Vision lifecycle: **data preparation & custom-weight deployment**, **3-tier benchmarking**, and **unified multi-framework reporting**.

---

## Current Baseline

- **Public surface:** 15 public modules, 329 public APIs, 100% passing `audit_public_api.py --all` (source, docstrings, docs, runnable examples, dogfooding, and 92 Colab tutorial notebooks).
- **Model registry (`klygo/models/models.json`):** **65 official pretrained checkpoints** across 11 external AI frameworks (all 17 registered model lines at full official variant coverage) plus **2 native PyTorch/Keras demo architectures** (`67` total registry entries).
- **Automated quality gates:** 907 unit tests (`test/`), 6/6 Core CI & Docs Audit green on Ubuntu and Windows across Python 3.10, 3.12, and 3.14.
- **Level-1 GPU verification:** 38/38 checkpoints verified PASS on Google Colab T4 across all 12 compatibility modules (with 14 newly added Colab-ready checkpoints queued for T4 verification).

---

## Pillar 1 — `datasets` <-> `models.load(weights=...)` (Closed-Loop Training & Deployment)

Klygo intentionally keeps native training loops owned by each upstream framework (Ultralytics, RF-DETR, Hugging Face `Trainer`, Keras `.fit()`, Torchvision, Detectron2, MMDetection, PaddleDetection) while owning the **before-training** and **after-training** contracts end to end.

### 1.1 Split-Aware Dataset Export (`klygo.datasets`)
- Ensure `datasets.convert()` and `datasets.partition()` cleanly export ready-to-train split layouts (`train`, `val`/`valid`, `test`) for:
  - **YOLO** (`data.yaml`, `images/<split>/`, `labels/<split>/*.txt`) for Ultralytics YOLO and RT-DETR.
  - **COCO Detection JSON** (per-split `annotations/instances_<split>.json` or `<split>/_annotations.coco.json` containing `images`, `categories`, and detection `annotations` with `bbox`, `category_id`, `area`, `iscrowd: 0`) for RF-DETR, Detectron2, MMDetection, PaddleDetection, Hugging Face, Torchvision, and Keras.
  - **Pascal VOC XML** for VOC-native pipelines.
- Preserve sparse class IDs, deterministic split seeds, and zero cross-split leakage across all export formats.

### 1.2 Custom-Weight & Custom-Class Loading (`models.load(..., weights=...)`)
- Audit and standardize `weights=` loading across all built-in detector adapters so checkpoints fine-tuned on **custom datasets** (where `num_classes` and class `names` differ from the 80-class COCO default) load cleanly without manual subclassing:
  - Read class vocabularies (`self.names` / `self.original_names`) from checkpoint metadata when present, or accept explicit class maps cleanly where upstream formats omit names (e.g., raw PyTorch `state_dict` or TF `SavedModel`).
  - Verify `models.export()` -> `config.set(cfg, "model.weights", ...)` -> `models.load(cfg)` round-trips cleanly across every supported backend.
  - Add focused unit tests and real-weight smoke tests covering non-COCO custom class counts (e.g., 2–10 custom classes).

---

## Pillar 2 — Complete 3-Tier `klygo.models.benchmark` Suite

Klygo's benchmark architecture is organized into three progressive tiers (`preset="compatibility"`, `"representative"`, and `"application"`), sharing `models.benchmark.config`, resumable checkpoints, bounded colorized/file logging, and isolated subprocess execution.

### 2.1 Level 1 — `compatibility` (Contract Verification)
- **Status:** Core suite complete (12 modules, 33 cases, direct GitHub Release `.zip` input download via `files.download` + `archive.extract`, UUIDv4 caching, 38/38 T4 PASS).
- **Remaining work:**
  - Execute and record Colab T4 verification for the **14 newly added checkpoints** (`rfdetr/base`, `ultralytics/rtdetr-l/x`, 4 `keras-hub/dfine-*`, `keras-hub/retinanet-resnet50-fpn-v2-coco`, `huggingface/florence-2-large`, 3 `tensorflow/ssd-mobilenet-*`, 2 `torchvision/faster-rcnn-*`), targeting **52/52 Colab T4 PASS**.

### 2.2 Level 2 — `representative` (Performance & Accuracy Parity)
- **Status:** Core orchestration implemented (`klygo/models/_benchmark_performance.py`, `_benchmark_data.py`), needs end-to-end GPU hardening and verification.
- **Remaining work:**
  - Audit and verify all 13 representative checkpoints (one per library) across `raw`, `native`, and `managed` execution paths (`batch`, `workers`, `prefetch`, `stream=False/True`).
  - Verify strict output/accuracy parity (`mAP@50-95`, `mAP@50`, `Precision`, `Recall`, `F1`) between upstream raw inference and Klygo managed inference under identical thresholds and seeds.
  - Ensure `models.benchmark.config`, `log_color`, `log_timezone`, `save_logs`, `timeout`, and resumable checkpoints work identically to Level 1.
  - Verify real-GPU execution on Colab T4/L4 and archive reproducible evidence.

### 2.3 Level 3 — `application` (End-to-End Pipeline Benchmark)
- **Status:** Reserved in `klygo/models/benchmark.py` (`preset="application"`).
- **Design & implementation scope:**
  - Benchmark realistic, multi-module Klygo application workflows end to end rather than isolated model forward passes:
    1. **Streaming Video Analytics Pipeline:** `media.load(stream=True)` -> `preprocessing.compose` -> `detector.predict(stream=True)` -> `postprocessing.compose` -> `graphics.draw` / `media.save_video`.
    2. **Dataset Evaluation & Curation Pipeline:** `datasets.load` -> `Detections.repredict` -> `metrics.evaluate` -> `mining.select` / `Detections.export`.
  - Measure application-level telemetry:
    - End-to-end throughput (`FPS` / `images/sec`) and latency percentiles (`P50`, `P95`, `P99`)
    - Time-to-first-frame (`TTFF`) for streaming pipelines
    - Peak host RSS and peak GPU VRAM (`torch.cuda.max_memory_allocated` / process memory)
    - End-to-end output fidelity (coordinate restoration accuracy after traced preprocessing + postprocessing)
  - Integrate seamlessly with `models.benchmark(..., preset="application")`, `detector.benchmark(preset="application")`, resumable `save=` checkpoints, and `models.benchmark.config`.

---

## Pillar 3 — Unified `klygo.reports` (Multi-Framework Training Logs & Benchmark Reporting)

Extend `klygo.reports` so experiment tracking and benchmark analysis share one consistent reporting and visualization layer (`klygo.reports` -> `klygo.graphics`).

### 3.1 Multi-Framework Training Log Loaders
- Extend `reports.load(source, format=...)` beyond `format="yolo"` (`results.csv` + `args.yaml`) with normalized parsers for major detection trainers:
  - `format="rfdetr"` (`log.txt` JSONL + `results.json`)
  - `format="hf"` (Hugging Face `trainer_state.json` `log_history` + `all_results.json`)
  - `format="mmdet"` (MMEngine `vis_data/scalars.json` JSONL)
  - `format="detectron2"` (`metrics.json` JSONL + `config.yaml`)
  - `format="csv"` (generic epoch/step CSV such as Keras `CSVLogger` or custom PyTorch logs)
- Normalize all formats into a common schema so existing `reports.aggregate_runs()`, `reports.threshold_audit()`, `graphics.curves()`, and `graphics.bars()` work identically regardless of which framework trained the model.

### 3.2 Benchmark Reporting (`Level 1 / 2 / 3`)
- Add first-class `klygo.reports` support for loading and summarizing `models.benchmark(...)` output directories (`report.json`, `checkpoint.json`, `benchmark.log`):
  - **Single-run summary:** pass/fail/skip/timeout counts, per-module status breakdown (Level 1), path-by-path throughput & mAP parity tables (Level 2), and end-to-end latency/VRAM/TTFF tables (Level 3).
  - **Cross-run comparison:** aggregate and compare multiple benchmark runs across models, hardware targets (CPU, T4, L4, A100), dtypes (`float32`, `float16`), and seeds (`Mean ± Std`).
  - **Export & visualization:** render Rich console summaries (`utils.tabulate`), export clean Markdown/JSON leaderboards, and plug directly into `klygo.graphics` chart builders.

---

## Recommended Execution Order & Quality Gates

1. **Phase A (Pillar 1):** Audit & harden `datasets` split-aware COCO/YOLO export and `models.load(..., weights=...)` custom-class support.
2. **Phase B (Pillar 2):** Verify the 14 new Level-1 checkpoints on Colab T4, harden & verify Level 2 (`representative`), then design and implement Level 3 (`application`).
3. **Phase C (Pillar 3):** Add multi-framework training log parsers and benchmark report loaders/aggregators in `klygo.reports`, paired with `klygo.graphics` charts.

Every phase must pass the repository quality gates before merge:
- `python .agents/skills/klygo-module-guides/scripts/audit_public_api.py --all`
- `python -m unittest discover -s test -t . -p "test*.py"`
- Full 1-to-1 sync across source (`klygo/`), tests (`test/`), runnable examples (`examples/`), English API docs (`docs/`), and Colab tutorial notebooks (`tutorials/`).
