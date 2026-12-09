# MMDetection: RTMDet Tiny

Return to the [training index](README.md). Target: MMDetection 3.3.0, compatible
MMEngine/MMCV and Torch. Use the [COCO layout](data.md#coco-and-tfrecord-conversion).
This complete configuration starts from the installed native RTMDet architecture
and replaces dataset, class head, simple augmentation, schedule and checkpoints.
It does not reproduce the official COCO training schedule.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Convert YOLO to COCO once; native CocoDataset and explicit pipelines. |
| Initialization and training | MMDetection 3.3.0 MMEngine Runner; native RTMDet config with a custom head. |
| Selection and artifacts | CocoMetric selects best by coco/bbox_mAP; full-state epoch .pth for resume. |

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

Run from the Klygo checkout. Set `MMDET_ROOT` to an upstream MMDetection checkout
containing `configs/`, or use the matching installed config path. Change the
three path values for your dataset; classes are read from its COCO categories.

```python
from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules
from klygo import files

register_all_modules()
upstream = files.resolve("artifacts/upstream/mmdetection")
data = files.resolve("artifacts/datasets/detection-coco")
run = files.resolve("artifacts/runs/mmdet")
annotations = files.load(data / "annotations/instances_train.json", verbose=False)
names = tuple(category["name"] for category in annotations["categories"])
epochs = 30
resume = False
files.mkdir(run)

cfg = Config.fromfile(str(upstream / "configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py"))
cfg.work_dir = str(run)
cfg.launcher = "none"
cfg.default_scope = "mmdet"
cfg.model.bbox_head.num_classes = len(names)
train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(type="Resize", scale=(640, 640), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="Pad", size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type="PackDetInputs"),
]
val_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="Resize", scale=(640, 640), keep_ratio=True),
    dict(type="Pad", size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type="LoadAnnotations", with_bbox=True),
    dict(
        type="PackDetInputs",
        meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
    ),
]
for split, training in (("train", True), ("val", False), ("test", False)):
    dataset = dict(
        type="CocoDataset",
        data_root=str(data),
        ann_file=f"annotations/instances_{split}.json",
        data_prefix=dict(img="images/"),
        metainfo=dict(classes=names),
        pipeline=train_pipeline if training else val_pipeline,
        test_mode=not training,
        filter_cfg=dict(filter_empty_gt=False) if training else None,
    )
    cfg[f"{split}_dataloader"] = dict(
        batch_size=4 if training else 1,
        num_workers=2,
        persistent_workers=True,
        sampler=dict(type="DefaultSampler", shuffle=training),
        dataset=dataset,
    )
    if not training:
        cfg[f"{split}_evaluator"] = dict(
            type="CocoMetric",
            ann_file=str(data / f"annotations/instances_{split}.json"),
            metric="bbox",
            format_only=False,
        )
cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=epochs, val_interval=1)
cfg.param_scheduler = [
    dict(
        type="CosineAnnealingLR",
        T_max=epochs,
        eta_min=0.00001,
        begin=0,
        end=epochs,
        by_epoch=True,
    )
]
cfg.custom_hooks = []
cfg.default_hooks.checkpoint.update(
    interval=1, save_best="coco/bbox_mAP", rule="greater"
)
cfg.resume = resume
cfg.dump(str(run / "training_config.py"))
Runner.from_cfg(cfg).train()
```

Set `resume=True` in the same experiment to use `last_checkpoint`. Set
`cfg.load_from` to an exact full-state epoch checkpoint when selecting one.
Use `load_from` with `resume=False` to initialize weights for a new run instead.
The original backbone initialization is retained; the custom class head is trained.
Class names follow the COCO category array order used by the native loader,
and training keeps empty ground-truth samples via filter_empty_gt=False.
[Native COCO reader](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/mmdet/datasets/coco.py).

## CLI and resume

After saving the resolved config above, omit the last `Runner` call and run from
the MMDetection repository. Use absolute paths when changing working directories.

```bash
python tools/train.py /absolute/path/to/artifacts/runs/mmdet/training_config.py
python tools/train.py /absolute/path/to/artifacts/runs/mmdet/training_config.py --resume
python tools/test.py /absolute/path/to/artifacts/runs/mmdet/training_config.py /absolute/path/to/artifacts/runs/mmdet/best_coco_bbox_mAP_epoch_30.pth
```

The best filename contains the actual selected epoch; replace the example filename.
Keep `training_config.py`, `epoch_*.pth`, `best_*.pth`, `last_checkpoint`, and native
`TIMESTAMP/vis_data/scalars.json`. Run Python training under the desired native
Torch/CUDA device setup; CLI device visibility can use `CUDA_VISIBLE_DEVICES`.

## Weight directory

```text
artifacts/runs/mmdet/
  training_config.py
  best_coco_bbox_mAP_epoch_30.pth
  epoch_30.pth
  last_checkpoint
  TIMESTAMP/vis_data/scalars.json
```

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/mmdet"
detector = models.load("mmdet/rtmdet-tiny", weights=run, device="cuda:0")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="mmdet")
print(detector.names, report["best_metrics"])
```

Native checkpoint `dataset_meta` supplies class names. If several best files are
present, pass an exact weight file plus `model_config=.../training_config.py`.
Full-state `.pth` supports native resume; report-best selection is independent of
weight discovery. See the [native trainer](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/tools/train.py)
and [validation limits](validation.md).


## Validation status

The code is a native configuration recipe. Historical T4 evidence is a short
representative run, not execution of this full 30-epoch schedule.
See [execution evidence](validation.md). This pass checks authored code and
contracts; it does not rerun every optional backend or establish accuracy.
