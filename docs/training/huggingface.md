# Hugging Face: DETR

Return to the [training index](README.md). The complete recipe trains DETR using
Transformers Trainer, the native CocoDetection loader and native COCOeval. Use the recorded
Transformers 4.57.1 environment; the script rejects other versions because the
previous 5.x native resume attempt had missing/unexpected keys. Install the chosen
Torch/CUDA build, pycocotools, TensorBoard and compatible Transformers dependencies.


## Setup and dataset

Use the pinned Transformers 4.57.1 environment, a compatible Torch/Torchvision
build, pycocotools, TensorBoard and Accelerate. Convert a YOLO dataset once:

```python
from klygo import datasets

datasets.convert(
    "dataset",
    "artifacts/datasets/detection-coco",
    src_format="yolo",
    dst_format="coco",
    mode="preserve",
)
```

Native CocoDetection reads images/ and each COCO JSON directly. No custom
Dataset or example helper is needed. COCO foreground category IDs are remapped
to contiguous zero-based DETR head IDs only inside the processor collator;
validation converts predictions back to their original category IDs. Empty
annotations stay empty. The collator copies rows rather than mutating COCO.

## Full runnable source

The processor/model use their native from_pretrained methods. Trainer.train()
returns its native result; report loading is separate. This validation callback
uses native COCOeval, original validation images and at most 100 predictions
per image, preserving AP-based checkpoint selection. GPU visibility must be
selected before launching; Trainer owns device placement.
[Transformers Trainer](https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer).

```python
import torch
import transformers
from torchvision.datasets import CocoDetection
from transformers import AutoImageProcessor, AutoModelForObjectDetection
from transformers import Trainer, TrainerCallback, TrainingArguments
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from klygo import files, reports

source = "artifacts/datasets/detection-coco"
output = files.path("artifacts/runs/huggingface")
pretrained = "facebook/detr-resnet-50"
epochs, batch, seed = 2, 2, 42
device, fp16 = "cpu", False
resume = None

if transformers.__version__ != "4.57.1":
    raise RuntimeError("Use the verified transformers==4.57.1 training environment")
root = files.path(source)
train_dataset = CocoDetection(
    str(root / "images"), str(root / "annotations/instances_train.json")
)
val_dataset = CocoDetection(
    str(root / "images"), str(root / "annotations/instances_val.json")
)
category_ids = sorted(train_dataset.coco.cats)
category_to_label = {cid: index for index, cid in enumerate(category_ids)}
names = {
    index: train_dataset.coco.cats[cid]["name"]
    for index, cid in enumerate(category_ids)
}
if train_dataset.coco.cats != val_dataset.coco.cats:
    raise ValueError("Train and validation categories must agree")

processor = AutoImageProcessor.from_pretrained(pretrained)
model = AutoModelForObjectDetection.from_pretrained(
    pretrained,
    id2label=names,
    label2id={name: cid for cid, name in names.items()},
    ignore_mismatched_sizes=True,
)


def collate(items):
    images, targets = [], []
    for index, (image, annotations) in enumerate(items):
        images.append(image)
        targets.append(
            {
                "image_id": annotations[0]["image_id"] if annotations else index,
                "annotations": [
                    {**row, "category_id": category_to_label[row["category_id"]]}
                    for row in annotations
                ],
            }
        )
    return processor(images=images, annotations=targets, return_tensors="pt")


class ValidationAP(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        records = []
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                for index, (image, _) in enumerate(val_dataset):
                    inputs = processor(images=image, return_tensors="pt").to(
                        model.device
                    )
                    result = processor.post_process_object_detection(
                        model(**inputs),
                        threshold=0.001,
                        target_sizes=[image.size[::-1]],
                    )[0]
                    for i in result["scores"].argsort(descending=True)[:100]:
                        x1, y1, x2, y2 = result["boxes"][i].tolist()
                        records.append(
                            {
                                "image_id": val_dataset.ids[index],
                                "category_id": category_ids[int(result["labels"][i])],
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "score": float(result["scores"][i]),
                            }
                        )
        finally:
            model.train(was_training)
        if records:
            predictions = val_dataset.coco.loadRes(records)
        else:
            predictions = COCO()
            predictions.dataset = {**val_dataset.coco.dataset, "annotations": []}
            predictions.createIndex()
        evaluator = COCOeval(val_dataset.coco, predictions, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        recorded = {
            "eval_map": float(evaluator.stats[0]),
            "eval_map_50": float(evaluator.stats[1]),
        }
        metrics.update(recorded)
        self.trainer.log(recorded)
        return control


fingerprint = {
    str(files.relative(path, root)): files.hash(path)
    for path in files.find(root, "*", recursive=True)
    if files.is_file(path)
}
if resume is not None:
    saved = files.load(output / "training_manifest.json", verbose=False)
    if saved["files"] != fingerprint or saved["pretrained"] != pretrained:
        raise ValueError("Resume dataset or model source changed")
elif files.exists(output) and files.list_entries(output):
    raise FileExistsError("Use a new run directory or resume the original checkpoint")
files.mkdir(output)
files.save(
    output / "training_manifest.json",
    {"files": fingerprint, "pretrained": pretrained},
    overwrite=True,
    verbose=False,
)

arguments = TrainingArguments(
    output_dir=str(output),
    num_train_epochs=epochs,
    per_device_train_batch_size=batch,
    per_device_eval_batch_size=batch,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_map",
    greater_is_better=True,
    remove_unused_columns=False,
    label_names=["labels"],
    report_to=["tensorboard"],
    seed=seed,
    data_seed=seed,
    fp16=fp16,
    use_cpu=device == "cpu",
    dataloader_num_workers=0,
    save_total_limit=2,
)
callback = ValidationAP()
trainer = Trainer(
    model=model,
    args=arguments,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=collate,
    processing_class=processor,
    callbacks=[callback],
)
callback.trainer = trainer
train_result = trainer.train(resume_from_checkpoint=resume)
trainer.save_state()
export = output / "export"
trainer.save_model(str(export))
processor.save_pretrained(str(export))
report = reports.load(output, format="transformers", best="mAP50-95")
print(report["best_metrics"])
```

## Resume

Set resume to an actual checkpoint-STEP directory in a fresh process and keep
the same output directory, model source, dataset and class ordering. Trainer
restores optimizer, scheduler, RNG and its native state. epochs is the total
target. The final export saves both model and processor; it is for inference,
not full-state resume. There is no package-level DETR training CLI in this guide.

## Weight directory

```text
artifacts/runs/huggingface/
  training_manifest.json
  trainer_state.json
  checkpoint-STEP/
    config.json
    model.safetensors
    preprocessor_config.json
    trainer_state.json
    optimizer.pt
    scheduler.pt
    rng_state.pth
  export/
    config.json
    model.safetensors
    preprocessor_config.json
  runs/                         # native TensorBoard logger layout can vary
```

Trainer may use PyTorch binary or sharded weights depending on its configuration.
Retain all native checkpoint companions for resume. The final `export/` stores
model and processor, with the validation-best model loaded by Trainer before
export. The run resolver prefers this immediate export over optimizer checkpoints.
Older runs named `best_export/` still load when that exact directory is passed.
The newly standardized output directory is `export/`.

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/huggingface"
detector = models.load("huggingface/detr-resnet-50", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="transformers")
print(detector.names, report["best_metrics"])
```

## Architecture coverage

The same DETR recipe can select the compatible HF ResNet-50/101 and DC5 sources
through `pretrained`; choose the matching Klygo model ID when loading back.
Grounding DINO, Florence-2 and Locate Anything have different training contracts.
They have inference wrappers but are not covered by this supervised DETR recipe.
See [validation](validation.md) rather than interpreting one DETR run as all-VLM
training acceptance.


## Validation status

The actual collator and AP callback printed above passed local CPU component
checks with native CocoDetection/DetrImageProcessor/COCOeval: zero-based head
mapping, empty targets, unchanged original annotations, model-mode restoration,
and both nonempty and empty prediction evaluation. Fixed synthetic predictions
produced expected AP 0.5 and 0.0. This checks data/evaluator behavior, not DETR
training accuracy. Full pinned-version Trainer train/resume and GPU were not
re-executed; historical evidence stays in [validation](validation.md).
