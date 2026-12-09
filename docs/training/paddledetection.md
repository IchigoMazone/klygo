# PaddleDetection: PP-YOLOE+ S

Return to the [training index](README.md). Use a release/2.8.1 PaddleDetection
checkout and the compatible PaddleGPU/VisualDL environment in [validation](validation.md).
Prepare the [COCO dataset](data.md#coco-and-tfrecord-conversion) first. Run the
Python code with ppdet importable; the native Trainer below owns training.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Convert YOLO to COCO once; native COCODataSet and inherited YAML readers. |
| Initialization and training | PaddleDetection release/2.8.1 Trainer.train(); inherited PP-YOLOE+ initialization. |
| Selection and artifacts | Native evaluation saves best_model.pdparams; resume needs matching optimizer companions. |

Convert into a fresh destination once, before the native training code:

```python
from klygo import datasets

datasets.convert(
    source="dataset",
    target="artifacts/datasets/detection-coco",
    src_format="yolo",
    dst_format="coco",
    mode="preserve",
)
```

Keep the converted dataset unchanged on resume; conversion is not part of each epoch.

## Full runnable source

This creates a custom YAML with native inherited readers/model/loss/optimizer,
actual dataset paths and custom class count. It also copies the full YAML base
hierarchy into the run for later inference. The training entry uses a different
repository, so all paths are absolute.

```python
from klygo import files

upstream = files.resolve("artifacts/upstream/PaddleDetection")
data = files.resolve("artifacts/datasets/detection-coco")
output = files.resolve("artifacts/runs/paddle")
run = output / "custom_ppyoloe"
files.mkdir(run)
annotations = files.load(data / "annotations/instances_train.json", verbose=False)
categories = annotations["categories"]
names = {index: category["name"] for index, category in enumerate(categories)}
# A custom native YAML leaf; upstream files remain untouched.
custom = upstream / "configs/klygo/custom_ppyoloe.yml"
files.mkdir(custom.parent)
if files.exists(custom):
    raise FileExistsError("Choose a new custom config path instead of overwriting it")
config = {
    "_BASE_": ["../ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml"],
    "num_classes": len(names),
    "epoch": 80,
    "snapshot_epoch": 1,
    "save_dir": str(output),
    "use_gpu": True,
    "TrainDataset": {
        "name": "COCODataSet",
        "dataset_dir": str(data),
        "image_dir": "images",
        "anno_path": "annotations/instances_train.json",
        "data_fields": ["image", "gt_bbox", "gt_class", "is_crowd"],
        "allow_empty": True,
    },
    "EvalDataset": {
        "name": "COCODataSet",
        "dataset_dir": str(data),
        "image_dir": "images",
        "anno_path": "annotations/instances_val.json",
        "allow_empty": True,
    },
    "TestDataset": {
        "name": "ImageFolder",
        "dataset_dir": str(data),
        "anno_path": "annotations/instances_val.json",
    },
}
files.save(custom, config, verbose=False)
files.copy(upstream / "configs", run / "configs")
metadata = {
    "names": names,
    "model_config": "configs/klygo/custom_ppyoloe.yml",
}
files.save(run / "klygo-checkpoint.json", metadata, verbose=False)
print("Run:", run)
print("Config:", custom)
```

PP-YOLOE's native COCO loader assigns contiguous model indices using the dataset's
category order. Keep train/validation categories identical, and verify the loaded
native category/name mapping if your source annotation has unusual ordering.
Training explicitly allows empty entries, so background images are retained.
[Native COCO reader](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/ppdet/data/source/coco.py).
The copied YAML hierarchy is needed because `_BASE_` is resolved relative to each
YAML. This is not a request to copy datasets into run directories.

## Native Python training and resume

After generating the configuration above, call PaddleDetection's own Trainer.
The checkout must be installed/importable as ppdet in the selected Paddle
GPU environment. This follows the release/2.8.1 native training entry.

```python
import paddle
from ppdet.core.workspace import load_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config, check_gpu, check_version

resume = None  # Full native checkpoint prefix, without .pdparams/.pdopt.
paddle.set_device("gpu:0")
cfg = load_config(str(custom))
cfg.use_gpu = True
cfg.use_vdl = True
cfg.vdl_log_dir = str(run / "vdl")
check_config(cfg)
check_gpu(cfg.use_gpu)
check_version()

trainer = Trainer(cfg, mode="train")
if resume is not None:
    trainer.resume_weights(resume)
elif cfg.get("pretrain_weights"):
    trainer.load_weights(cfg.pretrain_weights)
trainer.train(validate=True)
```

For CPU use paddle.set_device("cpu") and cfg.use_gpu=False. For resume,
reuse the existing generated config and sidecar, set resume to the actual saved
epoch/model_final prefix, and rerun only this training cell in a fresh process.
Do not rerun one-time config generation into the existing run. Native resume
restores optimizer/schedule state; load_weights initializes a new fine-tuning run.
[Native training entry](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/tools/train.py).

## CLI and resume

Run from the PaddleDetection repository using the generated configuration:

```bash
python tools/train.py -c configs/klygo/custom_ppyoloe.yml --eval --use_vdl=True --vdl_log_dir=/absolute/path/to/artifacts/runs/paddle/custom_ppyoloe/vdl
python tools/eval.py -c configs/klygo/custom_ppyoloe.yml -o weights=/absolute/path/to/artifacts/runs/paddle/custom_ppyoloe/best_model.pdparams
python tools/train.py -c configs/klygo/custom_ppyoloe.yml --eval --use_vdl=True --vdl_log_dir=/absolute/path/to/artifacts/runs/paddle/custom_ppyoloe/vdl -r /absolute/path/to/artifacts/runs/paddle/custom_ppyoloe/model_final
```

Replace the resume prefix with the actual interrupted epoch prefix if
`model_final` does not exist. `-r` restores native optimizer/schedule state;
`pretrain_weights=...` only initializes weights for a new run. Keep the original
epoch/learning-rate recipe for resume, and start a fresh Python process.
Use `CUDA_VISIBLE_DEVICES` before launching the native process to select GPUs.

The CLI is an alternative to Trainer.train(validate=True), not a Klygo wrapper.
Use one entry per training session. [Native flags](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/docs/tutorials/GETTING_STARTED.md).

## Weight directory

```text
artifacts/runs/paddle/custom_ppyoloe/
  configs/klygo/custom_ppyoloe.yml
  configs/ppyoloe/               # complete inherited hierarchy retained
  configs/datasets/
  configs/runtime.yml
  klygo-checkpoint.json
  best_model.pdparams
  model_final.pdparams
  model_final.pdopt
  vdl/vdlrecords.*
```

Other native companion files can vary by release; retain them for resume. The
wrapper loads training `.pdparams` plus its YAML, not a static exported
`.pdmodel` graph. The default run resolver prefers best-model weights.

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/paddle/custom_ppyoloe"
detector = models.load(
    "paddledetection/ppyoloe-plus-s-coco", weights=run, device="gpu:0"
)
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="paddledet")
print(detector.names, report["best_metrics"])
```

Only retain one experiment leaf under `weights=run`. VisualDL must write below
that run for report discovery. The [native model recipe](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/configs/ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml)
provides the inherited model/pretrained initialization.


## Validation status

The direct Python Trainer construction, load_weights, resume_weights and
train(validate=True) match release/2.8.1 source. Guide checks require the actual
Python calls, not only CLI text. The current local environment lacks
PaddleDetection, so the new Python cell has source/API review and compilation,
not a new training execution. Historical short T4 results do not certify the
full inherited 80-epoch schedule. See [validation](validation.md).
