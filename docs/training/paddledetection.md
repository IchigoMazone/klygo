# PaddleDetection: PP-YOLOE+ S

Return to the [training index](README.md). Use a release/2.8.1 PaddleDetection
checkout and the compatible PaddleGPU/VisualDL environment in [validation](validation.md).
Prepare the [COCO dataset](data.md#coco-and-tfrecord-conversion) first. Run the
configuration code from Klygo, and native `tools/` commands from PaddleDetection.

## Complete configuration generation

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
categories = sorted(annotations["categories"], key=lambda category: int(category["id"]))
names = {index: category["name"] for index, category in enumerate(categories)}
# A custom native YAML leaf; upstream files remain untouched.
custom = upstream / "configs/klygo/custom_ppyoloe.yml"
files.mkdir(custom.parent)
if files.exists(custom):
    raise FileExistsError("Choose a new custom config path instead of overwriting it")
config = {
    "_BASE_": ["../ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml"],
    "num_classes": len(names), "epoch": 80, "snapshot_epoch": 1,
    "save_dir": str(output), "use_gpu": True,
    "TrainDataset": {
        "name": "COCODataSet", "dataset_dir": str(data),
        "image_dir": "images", "anno_path": "annotations/instances_train.json",
        "data_fields": ["image", "gt_bbox", "gt_class", "is_crowd"],
    },
    "EvalDataset": {
        "name": "COCODataSet", "dataset_dir": str(data),
        "image_dir": "images", "anno_path": "annotations/instances_val.json",
        "allow_empty": True,
    },
    "TestDataset": {
        "name": "ImageFolder", "dataset_dir": str(data),
        "anno_path": "annotations/instances_val.json",
    },
}
files.save(custom, config, verbose=False)
files.copy(upstream / "configs", run / "configs")
files.save(run / "klygo-checkpoint.json", {
    "names": names, "model_config": "configs/klygo/custom_ppyoloe.yml",
}, verbose=False)
print("Run:", run)
print("Config:", custom)
```

PP-YOLOE's native COCO loader assigns contiguous model indices using the dataset's
category order. Keep train/validation categories identical, and verify the loaded
native category/name mapping if your source annotation has unusual ordering.
The copied YAML hierarchy is needed because `_BASE_` is resolved relative to each
YAML. This is not a request to copy datasets into run directories.

## Native CLI training, evaluation and resume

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

Paddle's tools are the complete native training entry; Klygo does not expose a
second Python training loop for them. A Python application can use the backend's
Trainer directly, but should use its own installed-version setup rather than an
invented common Klygo Trainer. [Native flags](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/docs/tutorials/GETTING_STARTED.md).

## Weight directory and Klygo reload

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

```python
from klygo import models, reports

run = "artifacts/runs/paddle/custom_ppyoloe"
detector = models.load("paddledetection/ppyoloe-plus-s-coco", weights=run, device="gpu:0")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="paddledet")
print(detector.names, report["best_metrics"])
```

Only retain one experiment leaf under `weights=run`. VisualDL must write below
that run for report discovery. The [native model recipe](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.8.1/configs/ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml)
provides the inherited model/pretrained initialization.
