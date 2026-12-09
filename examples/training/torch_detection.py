"""Inactive legacy Torch/Torchvision detection recipe, retained as reference.

Use klygo.training.torch.train for supported training. This example is disabled
through EXAMPLE_ACTIVE; CLI and train() do not start an optimization run.
"""

EXAMPLE_ACTIVE = False
_INACTIVE_MESSAGE = (
    "This legacy detection example is inactive. Use klygo.training.torch.train "
    "or python -m examples.training.train."
)

if __name__ == "__main__" and not EXAMPLE_ACTIVE:
    print(_INACTIVE_MESSAGE)
    raise SystemExit(0)

import argparse
import random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, ToTensor, Resize
from klygo import files, models, reports, training
from ._common import fingerprint, load_split, reference_evaluate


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
    """Retained legacy recipe; disabled while EXAMPLE_ACTIVE is False."""
    if not EXAMPLE_ACTIVE:
        raise RuntimeError(_INACTIVE_MESSAGE)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    output = files.path(output)
    settings = files.load(files.path(source) / "data.yaml", verbose=False)
    names = settings["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    if set(names) != set(range(len(names))):
        raise ValueError("Training dataset class IDs must be contiguous from zero")
    if backend not in {"torch", "torchvision"}:
        raise ValueError("backend must be torch or torchvision")
    dataset_hash = fingerprint(source)
    if resume is not None:
        manifest = output / "training_manifest.json"
        saved = (
            files.load(manifest, verbose=False)
            if files.is_file(manifest)
            else torch.load(resume, map_location="cpu", weights_only=True)["config"]
        )
        if saved["dataset_sha256"] != dataset_hash:
            raise ValueError("Resume dataset fingerprint differs from saved run")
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
    loader = DataLoader(
        DetectionDataset(
            load_split(source, "train"), size=size, offset=0 if is_tiny else 1
        ),
        batch_size=batch,
        shuffle=True,
        num_workers=workers,
        collate_fn=collate,
        generator=generator,
        worker_init_fn=seed_worker,
    )
    validation = load_split(source, "val")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    protocol = {
        "evaluator": "pycocotools",
        "iou": [0.5 + 0.05 * i for i in range(10)],
        "confidence": 0.001,
        "nms_iou": 0.5,
        "max_detections": 100,
        "crowd": "bbox-only/non-crowd",
    }
    recipe = {
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "epochs": epochs,
        "batch": batch,
        "image_size": size,
        "evaluation_protocol": protocol,
        "backend": backend,
        "class_names": names,
        "augmentation": "deterministic resize",
        "pretrained": None,
        "ema": False,
    }

    def detection_step(model, batch, *, criterion, device):
        del criterion, device
        images, targets = batch
        losses = (
            region_loss(model(torch.stack(images)), targets, model.anchors, size)
            if is_tiny
            else model(images, targets)
        )
        return {**losses, "loss": sum(losses.values()), "num_samples": len(images)}

    def evaluate(model, loader, *, criterion, device):
        del model, criterion, device
        metrics, _ = reference_evaluate(detector, loader, names)
        files.save(
            output / "training_manifest.json", recipe, overwrite=True, verbose=False
        )
        return metrics

    model_config = (
        {
            "anchors": model.anchors.detach().cpu().tolist(),
            "num_classes": model.num_classes,
        }
        if is_tiny
        else architecture
    )
    training.torch.train(
        model,
        loader,
        optimizer,
        val_loader=validation,
        scheduler=scheduler,
        train_step=detection_step,
        validation_step=evaluate,
        metadata={
            "model_id": model_id,
            "backend": backend,
            "task": "Object-Detection",
            "names": native_names,
            "model_config": model_config,
            "preprocessing": {"image_size": size},
        },
        epochs=epochs,
        device=device,
        amp=amp,
        patience=patience,
        monitor="mAP50-95",
        mode="max",
        clip_grad=10.0,
        seed=seed,
        resume=resume,
        output=output,
    )
    config = files.load(output / "args.yaml", verbose=False)
    files.save(
        output / "args.yaml", {**config, **recipe}, overwrite=True, verbose=False
    )
    if evaluate_test:
        detector = models.load(
            model_id, weights=output / "weights/best.pth", device=device, **options
        )
        metrics, predictions = reference_evaluate(
            detector, load_split(source, "test"), names
        )
        files.save(
            output / "test_metrics.json",
            {"metrics": metrics, "evaluation_protocol": protocol},
            overwrite=True,
            verbose=False,
        )
        predictions.export(output / "test_predictions", overwrite=True)
    return reports.load(output, format="torch")


def main():
    if not EXAMPLE_ACTIVE:
        print(_INACTIVE_MESSAGE)
        return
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
