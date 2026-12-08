# Raw / Native / Managed validation

Validation date: 2026-12-08. Contract: `raw-forward-native-media-v1`.
See [inference modes](inference-modes.md) for behavior and migration.

## T4 execution

The final serial queue exited successfully. All 17 representative configurations
passed 17 benchmark cases each (289 total), using existing native training
checkpoints. The verifier checked exact Raw source identity, unchanged forward
payloads, Native batch/stream delivery, and Managed detections on the same model.

| Configuration | Runtime | Result |
|---|---|---|
| Torch TinyYOLOV2 | Torch | PASS |
| Torchvision Faster R-CNN | Torch | PASS |
| Hugging Face DETR | Torch, float16, device_map=auto | PASS |
| Ultralytics YOLO11 | Torch | PASS |
| Ultralytics YOLO-World | Torch | PASS |
| Keras TinyYOLOV2 | Keras Torch | PASS |
| Keras TinyYOLOV2 | Keras TensorFlow | PASS |
| KerasHub RetinaNet | Keras Torch | PASS |
| KerasCV YOLOv8 | Keras Torch | PASS |
| KerasHub D-FINE | Keras Torch | PASS |
| KerasHub D-FINE | Keras TensorFlow | PASS |
| RF-DETR | Torch | PASS |
| Detectron2 Faster R-CNN | Torch | PASS |
| MMDetection RTMDet | Torch | PASS |
| TensorFlow SSD SavedModel | TensorFlow | PASS, fixed batch 1 |
| PaddleDetection PP-YOLOE | Paddle | PASS |
| SuperGradients YOLO-NAS | Torch | PASS |

The workload contained two synthetic images, seed 42, one warmup and one measured
iteration. Native and Managed covered workers 0/2, prefetch 0/1, and stream off/on.
The benchmark batch was 2 except the fixed TensorFlow export (1). That export's
native rejection of batch 2 was also verified. Independent Native delivery checks
used batch 1/2 where supported. Raw used the original decoded image list; external
preparation was excluded from timing. HF used device=None, dtype=float16,
device_map=auto. Other dtype=None requests retained upstream defaults.

These are execution and integration probes, not pretrained quality or throughput
rankings. The checkpoints include small/custom architectures and short training
runs. AP execution is checked, but near-zero AP is not a quality regression claim.
The evaluation is Klygo 101-point AP at IoU .50:.95, not the complete COCO
crowd/ignore/maxDet evaluator. Evaluation conversion occurs outside throughput
and stage profiling; ready timing includes conversion. Backend payload boundaries
can include different amounts of native postprocessing.

## D-FINE training

Before the mode refactor, native D-FINE training passed on both Torch and
TensorFlow T4: empty/background targets, mixed padded targets, save/reload,
optimizer resume from step 3 to 4, and Native/Managed inference. This requires the
explicit reviewed KerasHub dependency patch described in
[training validation](../training/validation.md). It is not an automatic runtime
patch. JAX/XLA and static denoising-label paths were not validated.

## Local verification

The complete local suite passed: 930 tests in 231.707 seconds, with 36
environment-dependent skips and no failures/errors. The public API audit passed
for all modules (source, docs, examples and tutorial contracts). Git diff whitespace
validation passed. Two stale benchmark tests were migrated to the new contract;
their focused 10-test rerun also passed before the final complete suite. Source identity tests also cover tensors, dictionaries, paths, PIL,
NumPy, lists and generators; this does not imply that every backend accepts all
those input forms. Raw leaves rejection to the backend's existing forward path.

The mode refactor changed no concrete detector class or hooks file relative to
its starting snapshot (SHA256 verified). It does not validate every registry
variant. Florence-2, Locate Anything and Grounding DINO received fixture-based
contract checks; pretrained VLM GPU inference was not executed in this matrix.

## Evidence

The [Colab notebook](https://colab.research.google.com/drive/1QhoOL3pcY4AGZd5Q1J7nWCsQCx-Zp5uB)
contains the final queue result and per-configuration summaries.
A 43-file evidence archive is stored in the Colab runtime at
`/content/klygo-raw-native-managed-evidence-20261208.zip` (191299 bytes).
Its SHA256 is
`d23154623e3c398072e9e64d1f3c4800f14f0952dbc0a9dabd49872827cb90a3`.
ZIP integrity passed. It contains the verifier, queue driver, tested shared
sources, logs, and all 17 JSON reports; it excludes weights, media and environment
configuration. Runtime files are temporary until downloaded by the notebook user.
The archive has not been downloaded locally. Local artifact summaries are under
`artifacts/raw-native-managed-verification.json` (ignored by Git).
