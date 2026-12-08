"""Native HF Trainer workflow with a common validation evaluator and full exports.

Use a separate Transformers 4.57.1 environment. The tested 5.x Trainer produced
missing/unexpected DETR keys when restoring native checkpoints; that execution
is not counted as a valid resume. No conversion workaround is applied in Klygo.
"""

import argparse
from klygo import files, models, reports
from torch.utils.data import Dataset
import transformers
from transformers import Trainer, TrainerCallback, TrainingArguments
from ._common import fingerprint, load_split, reference_evaluate


class CocoDataset(Dataset):
    def __init__(self, frames):
        self.frames = frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        annotations = []
        for identity, (box, cid) in enumerate(zip(frame.boxes, frame.class_ids)):
            x1, y1, x2, y2 = map(float, box)
            annotations.append(
                {
                    "id": identity,
                    "image_id": index,
                    "category_id": cid,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
        return frame.image, {"image_id": index, "annotations": annotations}


class ReferenceAP(TrainerCallback):
    def __init__(self, detector, truth, names):
        self.detector, self.truth, self.names = detector, truth, names
        self.trainer = None

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        self.detector.model = model
        values, _ = reference_evaluate(self.detector, self.truth, self.names)
        if values["mAP50-95"] is None:
            raise ValueError(
                "Validation requires ground truth for AP checkpoint selection"
            )
        recorded = {"eval_map": values["mAP50-95"], "eval_map_50": values["mAP50"]}
        metrics.update(recorded)
        self.trainer.log(recorded)
        return control


def train(
    source,
    output,
    *,
    pretrained="facebook/detr-resnet-50",
    epochs=2,
    batch=2,
    seed=42,
    device="cuda:0",
    resume=None,
    fp16=False,
    evaluate_test=True,
):
    if transformers.__version__ != "4.57.1":
        raise RuntimeError(
            "This training recipe is verified against transformers==4.57.1; use its isolated environment"
        )
    output = files.path(output)
    if files.exists(output) and files.list_entries(output) and resume is None:
        raise FileExistsError(
            "Use a new run directory or explicitly resume a checkpoint"
        )
    dataset_hash = fingerprint(source)
    if resume is not None:
        saved = files.load(output / "training_manifest.json", verbose=False)
        if saved["dataset_sha256"] != dataset_hash:
            raise ValueError("Resume dataset fingerprint differs from saved run")
    files.mkdir(output)
    config = files.load(files.path(source) / "data.yaml", verbose=False)
    names = config["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    detector = models.load(
        "huggingface/detr-resnet-50",
        weights=pretrained,
        device=device,
        model_id2label=names,
        model_label2id={name: cid for cid, name in names.items()},
        model_ignore_mismatched_sizes=True,
    )
    processor = detector.processor
    validation = load_split(source, "val")
    callback = ReferenceAP(detector, validation, names)

    def collate(items):
        images, annotations = zip(*items)
        return processor(
            images=list(images), annotations=list(annotations), return_tensors="pt"
        )

    args = TrainingArguments(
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
    manifest = {
        "seed": seed,
        "dataset_sha256": dataset_hash,
        "pretrained": pretrained,
        "transformers_version": transformers.__version__,
        "epochs": epochs,
        "batch": batch,
        "evaluation_protocol": {
            "evaluator": "pycocotools",
            "confidence": 0.001,
            "nms_iou": 0.5,
            "max_detections": 100,
            "crowd": "bbox-only/non-crowd",
        },
    }
    files.save(
        output / "training_manifest.json", manifest, overwrite=True, verbose=False
    )
    trainer = Trainer(
        model=detector.model,
        args=args,
        train_dataset=CocoDataset(load_split(source, "train")),
        eval_dataset=CocoDataset(validation),
        data_collator=collate,
        processing_class=processor,
        callbacks=[callback],
    )
    callback.trainer = trainer
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_state()
    export = output / "export"
    trainer.save_model(str(export))
    processor.save_pretrained(str(export))
    loaded = models.load("huggingface/detr-resnet-50", weights=export, device=device)
    if evaluate_test:
        metrics, predictions = reference_evaluate(
            loaded, load_split(source, "test"), names
        )
        files.save(
            output / "test_metrics.json",
            {
                "metrics": metrics,
                "evaluation_protocol": manifest["evaluation_protocol"],
            },
            overwrite=True,
            verbose=False,
        )
        predictions.export(output / "test_predictions", overwrite=True)
    return reports.load(output, format="transformers", best="mAP50-95")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--pretrained", default="facebook/detr-resnet-50")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    train(
        args.source,
        args.output,
        pretrained=args.pretrained,
        epochs=args.epochs,
        device=args.device,
        resume=args.resume,
        batch=args.batch,
        seed=args.seed,
        fp16=args.fp16,
        evaluate_test=not args.skip_test,
    )


if __name__ == "__main__":
    main()
