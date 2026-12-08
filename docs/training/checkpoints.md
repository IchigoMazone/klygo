# Training outputs, inference reload and reports

Return to the [training guide](README.md). A run directory groups native
artifacts; it does not replace the native trainer or convert checkpoints into
a common binary format. Move/copy the whole experiment when preserving resume,
not just its best inference weights.

## What to retain

| Backend | Inference artifact selected from run | Full-state resume input | Report source / format |
|---|---|---|---|
| Torch | `weights/best.pth`, then last | `weights/last.pth` plus run state | `results.csv`, `args.yaml` / `torch` |
| Torchvision | same example layout | `weights/last.pth` plus run state | same / `torch` |
| Ultralytics | `weights/best.pt`, then last | unstripped interrupted checkpoint; example `resumable_last.pt` | `results.csv`, `args.yaml` / `yolo` |
| Hugging Face | full pretrained export or recorded best `checkpoint-N/` | native Trainer checkpoint directory | root `trainer_state.json` log_history / `transformers` |
| Keras | best/last `.keras` with names/preprocessing | last full model and `training_state.json` | `history.csv`, `results.csv` or TensorBoard / `keras` |
| KerasCV | full native `.keras` plus sidecar | same native compile/optimizer recipe and checkpoint | same / `keras` |
| KerasHub | full native `.keras` plus sidecar | same native compile/optimizer recipe and checkpoint | same / `keras` |
| RF-DETR | `checkpoint_best_total.pth` preferred | full `last.ckpt` / native periodic `.ckpt` | native metrics CSV or log JSONL / `rfdetr` |
| Detectron2 | best/final `.pth` or `.pkl`, YAML, names | native optimizer checkpoint via `last_checkpoint` | `metrics.json` / `detectron2` |
| MMDetection | best `.pth` or last pointer, training `.py` | complete epoch/iteration `.pth` | timestamped `vis_data/scalars.json` / `mmdet` |
| SuperGradients | `ckpt_best.pth` then `ckpt_latest.pth` | native `ckpt_latest.pth` and original recipe | TensorBoard events / `super_gradients` |
| TensorFlow OD | one exported `saved_model.pb` directory | native checkpoint prefix with index/data companions | TensorBoard events / `tensorflow` |
| PaddleDetection | best/final `.pdparams`, training YAML, names | native prefix and `.pdopt`/companion state | VisualDL records / `paddledet` |

Names such as `best` describe the native trainer's selection rule. They do not
assert all backends used the same validation metric. Missing CSV/events are not
reconstructed from console logs or binary weights. Keep original checkpoint
companions even when Klygo inference uses only one of them.

## Directory example: MMDetection

```text
artifacts/runs/rtmdet-demo/
  training_config.py
  best_coco_bbox_mAP_epoch_2.pth
  epoch_2.pth
  last_checkpoint
  20261208_120000/
    vis_data/scalars.json
```

```python
from klygo import models, reports

run = "artifacts/runs/rtmdet-demo"
model = models.load("mmdet/rtmdet-tiny", weights=run, device="cuda:0")
report = reports.load(run, format="mmdet")
```

The model's native checkpoint dataset metadata supplies names. Custom configs
must match the saved head. A JSON sidecar is needed only when native metadata
or retained config cannot supply what that wrapper requires.

## Record missing vocabulary or architecture once

A bare tensor state dictionary cannot reveal human class names. Native
Detectron2 dataset registrations may not exist when reloading on a new machine.
Preserve actual training metadata, using native IDs, rather than a guessed
COCO/VOC vocabulary:

```python
from klygo import files

run = files.path("artifacts/runs/detectron2-demo")
files.save(
    run / "klygo-checkpoint.json",
    {
        "names": {0: "red_object", 1: "green_object"},
        "model_config": "training_config.yaml",
    },
    overwrite=True,
    verbose=False,
)
```

Use the real native mapping: Torchvision/TF foreground IDs may start at one,
while other custom datasets use zero-based IDs. Do not reindex sparse IDs just
to make a sidecar contiguous. The training config/head must match those IDs.

`model_config` is backend-specific: a native config path for MMDetection,
Detectron2 and Paddle; a constructor-settings mapping where the wrapper expects
one, such as RF-DETR. Do not pass a YAML filename to a backend expecting a mapping.
`preprocessing` must use the native processing metadata understood by that
wrapper; it is not a universal resize/normalization schema.

A file checkpoint `best.pth` can also carry `best.pth.json`. File sidecar metadata
overrides root metadata. Explicit `checkpoint_metadata`, `class_names` and
`model_config` remain available when loading an exact file. Relative architecture
paths in root metadata resolve against the run; those in file sidecars resolve
against the checkpoint's parent. Preserve inherited config files/custom imports
and fix native data paths when moving machines. JSON metadata does not bundle
those dependencies automatically.

For HF, keep config, model shards/indexes, image processor and any required
vocabulary/tokenizer files together in a genuine `save_pretrained` export.
For Keras, keep full model files and the family recipe's names/preprocessing
sidecars. For TensorFlow OD, keep the exported SavedModel and its class mapping;
training checkpoints alone cannot be used as SavedModel inference.

## Selection and ambiguity

Pass a registry identifier plus `weights=run`. A directory passed as the first
model argument does not auto-detect the backend. `model_weights=run` and metadata
model-group forms use the same resolver. Exact weight file paths retain their
existing behavior.

File-backed families prefer recognized best names, then a valid native
`last_checkpoint`, then recognized last/final names, then a single remaining
checkpoint. RF-DETR prefers best-total. HF first accepts a native pretrained
folder, then immediate `export/`/`exported/`, otherwise recorded trainer best or
highest numeric checkpoint step. The HF recipe now writes `export/`, so passing
the run root chooses that complete model/processor export. For older runs with
`best_export/`, pass that exact export directory explicitly. A TensorFlow run must contain
exactly one SavedModel export. See the [complete resolver contract](../models/api/load.md#load-a-native-run-directory).

Multiple best candidates are not ranked by modification time or silently
compared using unrelated metrics. A parent containing several run leaves is
usually ambiguous. Choose the actual experiment leaf, or explicitly select:

```python
from klygo import models

model = models.load(
    "mmdet/rtmdet-tiny",
    weights="artifacts/runs/rtmdet-demo/best_coco_bbox_mAP_epoch_2.pth",
    model_config="artifacts/runs/rtmdet-demo/training_config.py",
    device="cuda:0",
)
```

Directory discovery is read-only. The resolved file/config metadata is retained
by the loaded wrapper for export and benchmark reload. This selection is for
inference, not a request to resume a native optimizer.

## Read the actual native logs

```python
from klygo import reports

report = reports.load(
    "artifacts/runs/rtmdet-demo",
    format="mmdet",
    best="mAP50-95",
    mode="max",
)
print(report["config"])
print(report["best_epoch"])
print(report["best_metrics"])
print(report["history"])
print(report["total_time_s"])
```

Use the table's format; format is explicit, not inferred from the model object.
The six fields are `source`, `config`, `best_epoch`, `total_time_s`, `best_metrics`
and `history`. `best="auto"` selects finite AP50:95, then AP50, then last with a
recorded fallback reason. Loss selection uses a recorded loss key and `mode="min"`.
Metrics unavailable from native logs remain None. F1 requires compatible native
precision and recall; missing values are not fabricated.

Step-only logs retain `config.axis="step"`, `config.best_step`, and
`best_epoch=None`. RF-DETR/Keras zero-based epochs are normalized to completed
epochs with native coordinates preserved. MMDetection scans timestamped scalar
files across resume sessions. Retain the whole run to preserve that history.
TensorBoard/VisualDL paths must lie under the supplied root. Do not combine
several independent experiments under one root and interpret merged events as
one training session. Report-best selection does not change any weight file.
See [reports.load](../reports/api/load.md) for selection and normalization details.

## Troubleshooting

| Symptom | Check / correction |
|---|---|
| No supported native checkpoint | Point to the actual completed run leaf. Export TF SavedModel or a supported RF inference `.pth` first. |
| Ambiguous best/config | Keep distinct runs separate or pass the exact file and native model_config. |
| Custom checkpoint requires names | Preserve native label metadata or add the real names to a sidecar; do not infer names from class count. |
| Config inheritance/import fails after moving | Keep the base hierarchy/custom code and correct native path references. |
| Missing report logs | Enable/preserve CSVLogger, TensorBoard, VisualDL or the native JSONL writer. Weights alone are insufficient. |
| best_epoch / AP / time is None | The native source may only record steps, no validation, or no total duration. Keep missing values missing. |
| Resume restarts optimizer | Use a full native state checkpoint, not a stripped best/inference export. |
| Resume fingerprint differs | Use the original dataset contents or start a new experiment intentionally. |
| Keras engine change has no effect | Set KERAS_BACKEND before importing Keras in a fresh process. |
| D-FINE fails on background batches | Apply the explicit reviewed KerasHub patch before starting a fresh worker. |
| HF resume has missing/unexpected keys | Use the validated Transformers 4.57.1 environment for this example. |
| Mixed backend dependency conflicts | Use separate compatible environments; do not assume all 13 share one install. |

## Validation boundaries

Native train/resume evidence, newer directory discovery tests, report parser
fixtures and documentation checks are separate claims. Refer to
[validation](validation.md) for what ran on T4, and
[mode validation](../models/inference-validation.md) for Raw/Native/Managed.
The new directory resolver was exercised against real Torch CPU weights and
family fixtures, not all 13 native GPU environments. Saving only a checkpoint
folder does not guarantee native trainer portability or bitwise reproducibility.
