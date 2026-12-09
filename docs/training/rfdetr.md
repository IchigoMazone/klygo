# RF-DETR Nano

Return to the [training index](README.md). Use an isolated RF-DETR training
environment; the recorded native acceptance used 1.13.0. This recipe uses the
native YOLO dataset loader (`dataset_file="yolo"`) and zero-based class IDs from
[data.yaml](data.md#yolo-dataset). The existing T4 evidence used native COCO data;
this newly documented YOLO recipe has not been rerun on T4.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Native YOLO dataset_file loader reads data.yaml; no conversion or custom Dataset. |
| Initialization and training | Pinned RF-DETR 1.13.0 native train; constructor initializes pretrained Nano weights. |
| Selection and artifacts | Native validation selects inference .pth; last.ckpt retains full resume state. |


## Full runnable source

```python
from rfdetr import RFDETRNano
from klygo import files

source = files.resolve("artifacts/datasets/detection")
run = files.resolve("artifacts/runs/rfdetr")
settings = files.load(source / "data.yaml", verbose=False)
names = settings["names"]
if isinstance(names, list):
    names = dict(enumerate(names))
names = {int(cid): label for cid, label in names.items()}
if set(names) != set(range(len(names))):
    raise ValueError("This recipe requires contiguous zero-based classes")
files.mkdir(run)
architecture = {"num_classes": len(names), "resolution": 384}
model = RFDETRNano(**architecture)
metadata = {
    "names": names,
    "model_config": architecture,
}
files.save(run / "klygo-checkpoint.json", metadata, overwrite=True, verbose=False)
train_options = {
    "dataset_file": "yolo",
    "dataset_dir": str(source),
    "output_dir": str(run),
    "epochs": 30,
    "batch_size": 2,
    "grad_accum_steps": 4,
    "num_workers": 2,
    "tensorboard": True,
}
model.train(**train_options)
```

The variant constructor initializes its native pretrained model and resizes the
custom class head. This code fixes architecture and dataset labels explicitly.
Do not assume another RF-DETR version accepts the same train options.

For full-state resume use a fresh process and the same architecture/dataset:

```python
model = RFDETRNano(**architecture)
model.train(**train_options, resume=str(run / "last.ckpt"))
```

## CLI and resume

RF-DETR's Lightning CLI requires the `train` and `cli` extras. Save this complete
config as `artifacts/configs/rfdetr_nano.yaml`, using absolute dataset/run paths:

```yaml
model:
  model_config:
    class_path: rfdetr.config.RFDETRNanoConfig
    init_args:
      num_classes: 2
      resolution: 384
  train_config:
    class_path: rfdetr.config.TrainConfig
    init_args:
      dataset_file: yolo
      dataset_dir: /absolute/path/to/artifacts/datasets/detection
      output_dir: /absolute/path/to/artifacts/runs/rfdetr
      epochs: 30
      batch_size: 2
      grad_accum_steps: 4
      num_workers: 2
      tensorboard: true
```

```bash
python -m pip install "rfdetr[train,cli]==1.13.0"
rfdetr fit --config artifacts/configs/rfdetr_nano.yaml
rfdetr fit --config artifacts/configs/rfdetr_nano.yaml --ckpt_path /absolute/path/to/artifacts/runs/rfdetr/last.ckpt
```

CLI support and argument forwarding changed across RF-DETR releases. Compare
`rfdetr fit --help` with the installed release before switching a Python recipe
to CLI. The new CLI configuration above has source/schema review, not a new GPU
execution result. Preserve sidecar names/config when choosing the CLI route.
[Native CLI contract](https://rfdetr.roboflow.com/latest/reference/training/) and
[native Nano config](https://github.com/roboflow/rf-detr/blob/develop/configs/rfdetr_nano.yaml).

## Weight directory

```text
artifacts/runs/rfdetr/
  klygo-checkpoint.json
  training_config.json
  checkpoint_best_total.pth
  checkpoint_best_regular.pth
  checkpoint_best_ema.pth
  last.ckpt
  metrics.csv
  logs/                         # exact logger subdirectory depends on version
```

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/rfdetr"
detector = models.load("rfdetr/nano", weights=run, device="cuda:0")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="rfdetr")
print(detector.names, report["best_metrics"])
```

Klygo prefers `checkpoint_best_total.pth`. Keep `last.ckpt` for native optimizer
resume; it is not Klygo's inference fallback. Best `.pth` files are lightweight
inference artifacts. Preserve native model resolution and all nondefault
constructor options in `model_config`. See [resume details](https://rfdetr.roboflow.com/latest/learn/train/advanced/)
and [validation](validation.md).


## Validation status

The native YOLO/CLI configuration is reviewed documentation; the historical T4
acceptance used native COCO. No new YOLO GPU training result is claimed here.
See [execution evidence](validation.md). This pass checks authored code and
contracts; it does not rerun every optional backend or establish accuracy.
