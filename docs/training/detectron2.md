# Detectron2: Faster R-CNN R50 FPN

Return to the [training index](README.md). Install a Detectron2 build matching
Torch/CUDA. Use the [COCO dataset](data.md#coco-and-tfrecord-conversion). This
example includes registration and a COCO evaluator, so validation AP is logged.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Convert YOLO to COCO once with the conversion below; native registered COCO loader. |
| Initialization and training | Native DefaultTrainer subclass; model-zoo initialization with a custom head. |
| Selection and artifacts | COCOEvaluator logs AP; periodic/final saves are not automatically AP-best. |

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

```python
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from klygo import files


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(
            dataset_name,
            tasks=("bbox",),
            distributed=False,
            output_dir=output_folder or cfg.OUTPUT_DIR + "/evaluation",
        )


data = files.resolve("artifacts/datasets/detection-coco")
run = files.resolve("artifacts/runs/detectron2")
files.mkdir(run)
for split in ("train", "val"):
    register_coco_instances(
        f"custom_{split}",
        {},
        str(data / f"annotations/instances_{split}.json"),
        str(data / "images"),
    )
# Dataset loading establishes native contiguous IDs from COCO category IDs.
DatasetCatalog.get("custom_train")
names = MetadataCatalog.get("custom_train").thing_classes

cfg = get_cfg()
architecture = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
cfg.merge_from_file(model_zoo.get_config_file(architecture))
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(architecture)
cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(names)
cfg.MODEL.DEVICE = "cuda:0"
cfg.DATASETS.TRAIN = ("custom_train",)
cfg.DATASETS.TEST = ("custom_val",)
cfg.DATALOADER.NUM_WORKERS = 2
cfg.SOLVER.IMS_PER_BATCH = 2
cfg.SOLVER.BASE_LR = 0.00025
cfg.SOLVER.MAX_ITER = 3000
cfg.SOLVER.STEPS = ()
cfg.SOLVER.CHECKPOINT_PERIOD = 500
cfg.TEST.EVAL_PERIOD = 500
cfg.OUTPUT_DIR = str(run)
metadata = {
    "names": dict(enumerate(names)),
    "model_config": "training_config.yaml",
}
# cfg.dump() is native YAML text; preserve it rather than serializing a string scalar.
with (run / "training_config.yaml").open("w", encoding="utf-8") as stream:
    stream.write(cfg.dump())
files.save(run / "klygo-checkpoint.json", metadata, overwrite=True, verbose=False)

trainer = Trainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
```

For full-state resume, repeat dataset registration in a fresh process, keep the
same class ordering/config, set the desired total `MAX_ITER`, construct a fresh
Trainer and call `resume_or_load(resume=True)`. This reads `last_checkpoint`.
Registration names are process-wide; run independent training experiments in
separate processes. The evaluator belongs to the training subclass above.

## Resume

Use the same native Trainer(cfg), registered datasets and output directory in a
fresh process. Call trainer.resume_or_load(resume=True) before trainer.train().
The existing last_checkpoint selects full native state. DefaultTrainer is the
training API; a custom Python script invoking it is not an installed CLI.

## Weight directory

```text
artifacts/runs/detectron2/
  training_config.yaml
  klygo-checkpoint.json
  model_0002499.pth
  model_final.pth
  last_checkpoint
  metrics.json
  events.out.tfevents.*
```

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/detectron2"
detector = models.load("detectron2/faster-rcnn-r50-fpn", weights=run, device="cuda:0")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="detectron2")
print(detector.names, report["best_metrics"])
```

The sidecar preserves the actual contiguous model names, so inference does not
need dataset registration. DefaultTrainer saves periodic/final checkpoints, not
a validation-best checkpoint automatically. Report-best AP does not create one.
Keep optimizer checkpoints for resume; keep YAML and sidecar for inference.
See [native registration](https://detectron2.readthedocs.io/en/latest/tutorials/datasets.html)
and [validation limits](validation.md).


## Validation status

The code is a native configuration/registration recipe. Historical T4 evidence
is representative and does not certify a new full 3000-iteration training run.
See [execution evidence](validation.md). This pass checks authored code and
contracts; it does not rerun every optional backend or establish accuracy.
