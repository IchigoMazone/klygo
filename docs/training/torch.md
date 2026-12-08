# Torch: Tiny YOLOv2

Return to the [training index](README.md). This is a complete native Torch
optimization recipe: dataset, collate, target assignment, loss, backward, AMP,
optimizer/scheduler, validation AP, best/last saves, resume and reports. It is an
example implementation, not an exported Klygo Trainer or the full Darknet recipe.
It constructs the actual Tiny YOLOv2 graph; `weights=None` does not mean a model
without a graph. The fresh Tiny model is random-initialized.

## Setup and dataset

From the Klygo checkout, install the Torch environment and `training-reports`
extras. The reference evaluator needs pycocotools and TensorBoard. Use the
[YOLO dataset layout](data.md#yolo-dataset) with contiguous zero-based labels.
Set the image size to a positive multiple of 32; the smoke recipe defaults to 64.
The model's anchor layout and class head are encoded in its native checkpoint.

## Python API and CLI

```python
from examples.training.torch_detection import train

report = train(
    "artifacts/datasets/detection", "artifacts/runs/torch",
    backend="torch", epochs=2, size=64, batch=2, seed=42,
    device="cpu", workers=0, amp=False, evaluate_test=False,
)
print(report["history"])
```

```bash
python -m examples.training.torch_detection artifacts/datasets/detection artifacts/runs/torch --backend torch --epochs 1 --size 64 --batch 2 --seed 42 --device cpu --skip-test
python -m examples.training.torch_detection artifacts/datasets/detection artifacts/runs/torch --backend torch --epochs 2 --size 64 --batch 2 --seed 42 --device cpu --resume artifacts/runs/torch/weights/last.pth
python -m examples.training.torch_detection --help
```

For CUDA use `--device cuda:0 --amp`. `--epochs` is the total target; CPU does
not accept this recipe's `--amp`. `--workers` controls DataLoader workers;
`--patience` controls validation early stopping. Omit `--skip-test` only for the
final held-out evaluation. The callable accepts the same training controls.
There is no separate native `torch train` CLI; the commands invoke this example.

## Weight directory and resume

```text
artifacts/runs/torch/
  args.yaml
  results.csv
  train.log
  weights/best.pth
  weights/last.pth
  logs/events.out.tfevents.*
  test_metrics.json             # final evaluation only
  test_predictions/             # final evaluation only
```

The `.pth` dictionary contains `state_dict`, `names`, `model_config`,
`preprocessing`, completed epoch/step, optimizer, scheduler, GradScaler, RNG and
sampler state. Resume reads the full last checkpoint and verifies the dataset
fingerprint. Weights alone cannot resume optimizer state or reveal class names.
Keep the whole run; inference chooses best while resume uses last. The training
loop switches `model.train()`/`model.eval()` explicitly; `nn.Module.train()`
itself does not perform optimization.

## Reload weights and read the report

```python
from klygo import models, reports

run = "artifacts/runs/torch"
detector = models.load("torch/tiny-yolov2-voc", weights=run, device="cpu")
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="torch")
print(detector.names, report["best_metrics"])
```

## Full recipe source

The listing below is synchronized with the [executable module](../../examples/training/torch_detection.py). Run it through the CLI above from the repository root; imports
from `examples.training` are repository helpers, not public Klygo APIs.

```python
"""Train native Tiny YOLOv2 or Torchvision; save, resume and evaluate custom checkpoints.

Example: python -m examples.training.torch_detection DATASET RUN --backend torch --epochs 2
Requires a partitioned, bbox-only YOLO dataset and pycocotools. This is an example,
not a Klygo Trainer API. Tiny YOLOv2 uses the explicit anchor loss below, not a
claim of reproducing Darknet's complete optimizer/loss recipe.
"""

import argparse
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, ToTensor, Resize
from klygo import files, models, reports
from examples.training._common import fingerprint, load_split, reference_evaluate


class DetectionDataset(Dataset):
    def __init__(self, frames, *, size, offset):
        self.frames, self.size, self.offset = frames, size, offset
        self.processor = Compose([Resize((size, size)), ToTensor()])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        frame = self.frames[index]
        width, height = frame.image_size
        boxes = torch.as_tensor(
            np.asarray(frame.boxes).copy(), dtype=torch.float32
        ).reshape(-1, 4)
        boxes *= torch.tensor([self.size / width, self.size / height] * 2)
        return self.processor(frame.image), {
            "boxes": boxes,
            "labels": torch.tensor(frame.class_ids, dtype=torch.long) + self.offset,
        }


def collate(batch):
    return tuple(map(list, zip(*batch)))


def seed_worker(worker):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def region_loss(logits, targets, anchors, size):
    """Anchor assignment, xy/wh regression, objectness BCE and class CE on logits."""
    batch, height, width, count, channels = logits.shape
    target = torch.zeros_like(logits)
    occupied = set()
    for b, objects in enumerate(targets):
        for box, cid in zip(objects["boxes"], objects["labels"]):
            center = (box[:2] + box[2:]) / 2 / size * logits.new_tensor([width, height])
            wh = (box[2:] - box[:2]) / size * logits.new_tensor([width, height])
            if torch.any(wh <= 0):
                raise ValueError("Training boxes must have positive area")
            cell = center.floor().long()
            col, row = int(cell[0]), int(cell[1])
            overlap = torch.minimum(anchors, wh).prod(-1)
            quality = overlap / (anchors.prod(-1) + wh.prod() - overlap)
            candidates = quality.argsort(descending=True).tolist()
            anchor = next(
                (a for a in candidates if (b, row, col, a) not in occupied), None
            )
            if anchor is None:
                raise ValueError(
                    "More objects occupy one grid cell than available anchors"
                )
            occupied.add((b, row, col, anchor))
            target[b, row, col, anchor, :2] = center - cell
            target[b, row, col, anchor, 2:4] = (wh / anchors[anchor]).log()
            target[b, row, col, anchor, 4] = 1
            target[b, row, col, anchor, 5 + int(cid)] = 1
    positive = target[..., 4].bool()
    objectness = F.binary_cross_entropy_with_logits(
        logits[..., 4], target[..., 4], reduction="none"
    )
    objectness = (objectness * torch.where(positive, 5.0, 0.5)).mean()
    if positive.any():
        xy = F.mse_loss(logits[..., :2][positive].sigmoid(), target[..., :2][positive])
        wh = F.mse_loss(logits[..., 2:4][positive], target[..., 2:4][positive])
        classes = F.cross_entropy(
            logits[..., 5:][positive], target[..., 5:][positive].argmax(-1)
        )
    else:
        xy = wh = classes = logits.sum() * 0
    return {"objectness": objectness, "xy": xy, "wh": wh, "classification": classes}


def save_checkpoint(path, state):
    temporary = files.path(str(path) + ".pending")
    torch.save(state, temporary)
    temporary.replace(path)


def train(
    source,
    output,
    *,
    backend="torch",
    epochs=2,
    size=64,
    batch=2,
    seed=42,
    device="cpu",
    resume=None,
    patience=20,
    workers=0,
    amp=False,
    evaluate_test=True,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    device = torch.device(device)
    if amp and device.type != "cuda":
        raise ValueError("AMP in this example requires CUDA")
    output = files.path(output)
    if files.exists(output) and files.list_entries(output) and resume is None:
        raise FileExistsError("Use a new run directory or pass resume=last.pth")
    files.mkdir(output / "weights")
    settings = files.load(files.path(source) / "data.yaml", verbose=False)
    names = settings["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    if set(names) != set(range(len(names))):
        raise ValueError("Training dataset class IDs must be contiguous from zero")
    is_tiny = backend == "torch"
    native_names = names if is_tiny else {cid + 1: name for cid, name in names.items()}
    model_id = (
        "torch/tiny-yolov2-voc"
        if is_tiny
        else "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn"
    )
    architecture = (
        {}
        if is_tiny
        else {"min_size": size, "max_size": size, "box_score_thresh": 0.001}
    )
    options = {"image_size": size} if is_tiny else {}
    detector = models.load(
        model_id,
        weights=resume,
        class_names=native_names,
        model_config=architecture,
        device=device,
        **options,
    )
    model = detector.model
    train_frames = load_split(source, "train")
    validation = load_split(source, "val")
    loader = DataLoader(
        DetectionDataset(train_frames, size=size, offset=0 if is_tiny else 1),
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate,
        generator=generator,
        worker_init_fn=seed_worker,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best, best_epoch, stale, duration, global_step = (
        0,
        float("-inf"),
        None,
        0,
        0.0,
        0,
    )
    dataset_hash = fingerprint(source)
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"]["dataset_sha256"] != dataset_hash:
            raise ValueError("Resume dataset fingerprint differs from saved run")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best, best_epoch = (
            state["epoch"],
            state["best_metrics"]["mAP50-95"],
            state["best_epoch"],
        )
        stale, duration, global_step = (
            state["early_stopping"],
            state["training_time"],
            state["global_step"],
        )
        torch.set_rng_state(state["rng_state"]["torch"])
        random.setstate(state["rng_state"]["python"])
        generator.set_state(state["rng_state"]["sampler"])
        np_state = state["rng_state"]["numpy"]
        np.random.set_state(
            (np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:])
        )
        if device.type == "cuda" and "cuda" in state["rng_state"]:
            torch.cuda.set_rng_state_all(state["rng_state"]["cuda"])
    protocol = {
        "evaluator": "pycocotools",
        "iou": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        "max_detections": 100,
        "crowd": "bbox-only/non-crowd",
        "confidence": 0.001,
        "nms_iou": 0.5,
    }
    config = {
        "seed": seed,
        "dataset_sha256": dataset_hash,
        "epochs": epochs,
        "batch": batch,
        "image_size": size,
        "evaluation_protocol": protocol,
        "backend": backend,
        "device": str(device),
        "amp": amp,
        "torch_version": str(torch.__version__),
        "class_names": names,
        "optimizer": "SGD",
        "learning_rate": 0.001,
        "momentum": 0.9,
        "scheduler": "StepLR(step_size=10,gamma=.1)",
        "gradient_accumulation": 1,
        "gradient_clip_norm": 10.0,
        "global_step_unit": "successful optimizer updates",
        "pretrained": None,
        "ema": False,
        "augmentation": "deterministic resize",
        "patience": patience,
    }
    files.save(output / "args.yaml", config, overwrite=True, verbose=False)
    history = (
        files.load(output / "results.csv", verbose=False)
        if resume and files.is_file(output / "results.csv")
        else []
    )
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(output / "logs"))
    for epoch in range(start_epoch, epochs):
        begin = time.perf_counter()
        model.train()
        losses_sum = {}
        for images, targets in loader:
            images = [image.to(device) for image in images]
            targets = [
                {key: value.to(device) for key, value in target.items()}
                for target in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                losses = (
                    region_loss(
                        model(torch.stack(images)), targets, model.anchors, size
                    )
                    if is_tiny
                    else model(images, targets)
                )
                loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                global_step += 1
            for key, value in losses.items():
                losses_sum[key] = losses_sum.get(key, 0.0) + float(value.detach())
        scheduler.step()
        model.eval()
        metrics, _ = reference_evaluate(detector, validation, names)
        if metrics["mAP50-95"] is None:
            raise ValueError(
                "Validation must contain ground-truth objects for AP checkpoint selection"
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        duration += time.perf_counter() - begin
        improved = metrics["mAP50-95"] > best
        best, best_epoch, stale = (
            (metrics["mAP50-95"], epoch + 1, 0)
            if improved
            else (best, best_epoch, stale + 1)
        )
        row = {
            "epoch": epoch + 1,
            "step": global_step,
            "time": duration,
            **metrics,
            **{
                f"train/{key}": value / max(1, len(loader))
                for key, value in losses_sum.items()
            },
            "lr/pg0": optimizer.param_groups[0]["lr"],
        }
        for key, value in row.items():
            if key not in {"epoch", "step"} and value is not None:
                writer.add_scalar(key, value, global_step)
        writer.flush()
        history.append(row)
        files.save(output / "results.csv", history, overwrite=True, verbose=False)
        numpy_rng = np.random.get_state()
        rng = {
            "torch": torch.get_rng_state(),
            "python": random.getstate(),
            "sampler": generator.get_state(),
            "numpy": (numpy_rng[0], numpy_rng[1].tolist(), *numpy_rng[2:]),
        }
        if device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state_all()
        model_config = (
            {
                "anchors": model.anchors.detach().cpu().tolist(),
                "num_classes": model.num_classes,
            }
            if is_tiny
            else architecture
        )
        checkpoint = {
            "format_version": 1,
            "backend": backend,
            "task": "Object-Detection",
            "model_id": model_id,
            "state_dict": model.state_dict(),
            "model_config": model_config,
            "names": native_names,
            "preprocessing": {"image_size": size},
            "epoch": epoch + 1,
            "global_step": global_step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "rng_state": rng,
            "config": config,
            "metrics": metrics,
            "best_metrics": {"mAP50-95": best},
            "best_epoch": best_epoch,
            "early_stopping": stale,
            "training_time": duration,
        }
        save_checkpoint(output / "weights" / "last.pth", checkpoint)
        if improved:
            save_checkpoint(output / "weights" / "best.pth", checkpoint)
        with (output / "train.log").open("a", encoding="utf-8") as stream:
            stream.write(
                f"epoch={epoch+1} step={global_step} mAP={metrics['mAP50-95']:.6f} time_s={duration:.3f}\n"
            )
        print(row, flush=True)
        if stale >= patience:
            break
    writer.close()
    if evaluate_test:
        detector = models.load(
            model_id, weights=output / "weights" / "best.pth", device=device, **options
        )
        test_metrics, predictions = reference_evaluate(
            detector, load_split(source, "test"), names
        )
        files.save(
            output / "test_metrics.json",
            {"metrics": test_metrics, "evaluation_protocol": protocol},
            overwrite=True,
            verbose=False,
        )
        predictions.export(output / "test_predictions", overwrite=True)
    return reports.load(output, format="torch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--backend", choices=("torch", "torchvision"), default="torch")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--resume")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    train(
        args.source,
        args.output,
        backend=args.backend,
        epochs=args.epochs,
        device=args.device,
        resume=args.resume,
        batch=args.batch,
        seed=args.seed,
        size=args.size,
        workers=args.workers,
        patience=args.patience,
        amp=args.amp,
        evaluate_test=not args.skip_test,
    )


if __name__ == "__main__":
    main()
```
