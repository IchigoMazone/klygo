# SuperGradients: YOLO-NAS S

Return to the [training index](README.md). Use the isolated SuperGradients 3.7.1
environment described in [validation](validation.md); NumPy/setuptools/native
package constraints differ from newer backends. The code below uses native
YOLO-format data loaders, a native loss/metric and native Trainer. No user-written
hidden YAML recipe is required.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Python uses native YOLO loaders; the alternative recipe CLI uses converted COCO. |
| Initialization and training | SuperGradients 3.7.1 Trainer; pretrained YOLO-NAS S with custom classes. |
| Selection and artifacts | Native validation mAP selects ckpt_best; full ckpt_latest supports native resume. |


## Full runnable source

```python
from super_gradients import Trainer, setup_device
from super_gradients.training import models as sg_models
from super_gradients.training.dataloaders.dataloaders import (
    coco_detection_yolo_format_train,
    coco_detection_yolo_format_val,
)
from super_gradients.training.losses import PPYoloELoss
from super_gradients.training.metrics import DetectionMetrics_050_095
from super_gradients.training.models.detection_models.pp_yolo_e import (
    PPYoloEPostPredictionCallback,
)
from klygo import files

source = files.resolve("artifacts/datasets/detection")
checkpoint_root = files.resolve("artifacts/runs/sg")
labels = files.load(source / "data.yaml", verbose=False)["names"]
classes = (
    labels
    if isinstance(labels, list)
    else [labels[key] for key in sorted(labels, key=int)]
)
setup_device(device="cuda", multi_gpu="OFF", num_gpus=1)
dataset_options = {
    "data_dir": str(source),
    "classes": classes,
    "input_dim": (640, 640),
}
loader_options = {"batch_size": 4, "num_workers": 2, "drop_last": False}
train_options = {
    **dataset_options,
    "images_dir": "images/train",
    "labels_dir": "labels/train",
}
val_options = {
    **dataset_options,
    "images_dir": "images/val",
    "labels_dir": "labels/val",
}
train_loader = coco_detection_yolo_format_train(
    dataset_params=train_options,
    dataloader_params=loader_options,
)
val_loader = coco_detection_yolo_format_val(
    dataset_params=val_options,
    dataloader_params=loader_options,
)
model = sg_models.get("yolo_nas_s", num_classes=len(classes), pretrained_weights="coco")
model.set_dataset_processing_params(
    **val_loader.dataset.get_dataset_preprocessing_params()
)
trainer = Trainer(experiment_name="yolo-nas", ckpt_root_dir=str(checkpoint_root))
training_params = dict(
    max_epochs=30,
    initial_lr=0.0001,
    lr_mode="cosine",
    optimizer="AdamW",
    optimizer_params=dict(weight_decay=0.0001),
    mixed_precision=True,
    average_best_models=False,
    loss=PPYoloELoss(use_static_assigner=False, num_classes=len(classes), reg_max=16),
    valid_metrics_list=[
        DetectionMetrics_050_095(
            score_thres=0.1,
            top_k_predictions=300,
            num_cls=len(classes),
            normalize_targets=True,
            post_prediction_callback=PPYoloEPostPredictionCallback(
                score_threshold=0.01,
                nms_top_k=1000,
                max_predictions=300,
                nms_threshold=0.7,
            ),
        )
    ],
    metric_to_watch="mAP@0.50:0.95",
    greater_metric_to_watch_is_better=True,
)
trainer.train(
    model=model,
    training_params=training_params,
    train_loader=train_loader,
    valid_loader=val_loader,
)
```

For interrupted resume, reuse the same loaders/architecture/recipe in a fresh
process and set `training_params["resume_path"]` to the actual full
`ckpt_latest.pth` before `trainer.train()`. Native resume behavior belongs to the
installed SG release. An explicit resume_path creates a new run leaf; use the
new path printed by Trainer when reading resumed checkpoints/reports and retain
the original leaf as well.
[Native checkpoint policy](https://github.com/Deci-AI/super-gradients/blob/master/documentation/source/Checkpoints.md).

## CLI and resume

SG also ships native recipes. This alternative uses the [converted COCO dataset](data.md#coco-and-tfrecord-conversion),
not the YOLO loaders above. Run in the SG environment with absolute paths:

```bash
python -m super_gradients.train_from_recipe --config-name=coco2017_yolo_nas_s multi_gpu=OFF num_gpus=1 experiment_name=yolo-nas ckpt_root_dir=/absolute/path/to/artifacts/runs/sg arch_params.num_classes=2 'dataset_params.class_names=[red_object,green_object]' dataset_params.train_dataset_params.data_dir=/absolute/path/to/artifacts/datasets/detection-coco dataset_params.train_dataset_params.subdir=images dataset_params.train_dataset_params.json_file=instances_train.json dataset_params.val_dataset_params.data_dir=/absolute/path/to/artifacts/datasets/detection-coco dataset_params.val_dataset_params.subdir=images dataset_params.val_dataset_params.json_file=instances_val.json dataset_params.train_dataloader_params.batch_size=4 dataset_params.val_dataloader_params.batch_size=4 training_hyperparams.max_epochs=30
```

Use `training_hyperparams.resume_path=/absolute/path/to/ckpt_latest.pth` with the
same native recipe for explicit resume. This CLI has its own shipped loss,
processing and schedule; it is an alternative to the Python settings, not a
promise of identical results. The upstream recipe is a demonstration recipe,
not the unpublished pretrained-model training schedule.
[Shipped recipe](https://github.com/Deci-AI/super-gradients/blob/3.7.1/src/super_gradients/recipes/coco2017_yolo_nas_s.yaml).

## Weight directory

```text
artifacts/runs/sg/yolo-nas/RUN_ID/
  ckpt_best.pth
  ckpt_latest.pth
  events.out.tfevents.*
  experiment_logs_*.txt
```

Native SG chooses the actual run leaf; use the path printed during training.
Do not pass a parent containing several independent RUN_ID directories.

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/sg/yolo-nas/RUN_ID"
detector = models.load("super-gradients/yolo-nas-s", weights=run, device="cuda:0")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="super_gradients")
print(detector.names, report["best_metrics"])
```

The native checkpoint must retain dataset processing parameters and class names.
If using a custom trainer that omits them, save the actual processing dictionary
in a supported checkpoint sidecar; do not guess normalization/resize values.
Keep native TensorBoard events for reports and full latest state for resume.
See [native detection objects](https://github.com/Deci-AI/super-gradients/blob/master/documentation/source/ObjectDetection.md).


## Validation status

Python and native recipe CLI are distinct workflows. Historical T4 evidence
does not certify the full 30-epoch settings or CLI/Python numerical equivalence.
See [execution evidence](validation.md). This pass checks authored code and
contracts; it does not rerun every optional backend or establish accuracy.
