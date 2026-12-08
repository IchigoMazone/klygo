# Detectron2: Faster R-CNN R50 FPN

Return to the [training index](README.md). Install a Detectron2 build matching
Torch/CUDA. Use the [COCO dataset](data.md#coco-and-tfrecord-conversion). This
example includes registration and a COCO evaluator, so validation AP is logged.

## Complete Python training

```python
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
from klygo import files

class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(
            dataset_name, tasks=("bbox",), distributed=False,
            output_dir=output_folder or cfg.OUTPUT_DIR + "/evaluation",
        )

data = files.resolve("artifacts/datasets/detection-coco")
run = files.resolve("artifacts/runs/detectron2")
files.mkdir(run)
for split in ("train", "val", "test"):
    register_coco_instances(
        f"custom_{split}", {},
        str(data / f"annotations/instances_{split}.json"), str(data / "images"),
    )
# Dataset loading establishes native contiguous IDs from COCO category IDs.
from detectron2.data import DatasetCatalog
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
with (run / "training_config.yaml").open("w", encoding="utf-8") as stream:
    stream.write(cfg.dump())
files.save(run / "klygo-checkpoint.json", {
    "names": dict(enumerate(names)), "model_config": "training_config.yaml",
}, overwrite=True, verbose=False)

trainer = Trainer(cfg)
trainer.resume_or_load(resume=False)
trainer.train()
```

For full-state resume, repeat dataset registration in a fresh process, keep the
same class ordering/config, set the desired total `MAX_ITER`, construct a fresh
Trainer and call `resume_or_load(resume=True)`. This reads `last_checkpoint`.
Registration names are process-wide; run independent training experiments in
separate processes. The evaluator belongs to the training subclass above.

## CLI support

Detectron2's upstream `tools/train_net.py` cannot see registrations made in an
unrelated Python process. Save the full Python code above as your own training
entry, e.g. `artifacts/scripts/train_detectron2.py`, and run:

```bash
python artifacts/scripts/train_detectron2.py
```

This is a script invocation, not an invented Klygo train command. For upstream
`tools/train_net.py --resume`, implement registration in that native entry or an
imported registration module first; merely passing the YAML is insufficient.

## Weight directory and Klygo reload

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
