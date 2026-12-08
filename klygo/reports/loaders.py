"""Load training runs and dataset partition summaries."""

from __future__ import annotations

import math
from os import PathLike
import tempfile
from typing import Any, Mapping, Optional

from klygo import archive, config, datasets, files, mining, validators
from klygo.models.detection.results import Detections


def load(
    source: str | PathLike[str],
    *,
    format: str = "yolo",
    best: str = "auto",
    mode: str = "auto",
    verbose: bool = False,
) -> dict[str, Any]:
    """Read native training artifacts without inventing missing observations.

    Parameters
    ----------
    source : str or os.PathLike[str]
        Native run directory or self-contained run archive.
    format : str, default='yolo'
        yolo, mmdet, super_gradients, rfdetr, transformers, keras, tensorflow,
        paddledet, detectron2 or torch. Specify the actual native format.
    best : str, default='auto'
        AP50:95 then AP50, last, or a recorded metric. Fitness must be recorded.
    mode : {'auto', 'min', 'max'}, default='auto'
        Selection direction; auto minimizes loss and maximizes other metrics.
    verbose : bool, default=False
        Show file-loading progress.

    Returns
    -------
    dict
        source, config, best_epoch, total_time_s, best_metrics and aligned history.
        Missing values are None; config records format, axis and best_step.
    """
    from ._training_logs import FORMATS, normalize, read

    validators.validate_type(format, str, "format")
    validators.validate_type(best, str, "best")
    validators.validate_type(mode, str, "mode")
    validators.validate_type(verbose, bool, "verbose")
    if format not in FORMATS:
        raise ValueError(f"Unsupported training log format: {format}")
    if mode not in {"auto", "min", "max"}:
        raise ValueError("mode must be auto, min or max")
    path = files.path(source)
    if not files.exists(path):
        raise FileNotFoundError(f"Training source not found: {source}")

    def report(root):
        rows, settings = read(root, format)
        settings, epoch, runtime, metrics, history = normalize(rows, settings, format, best, mode)
        return {"source": str(source), "config": settings, "best_epoch": epoch,
                "total_time_s": runtime, "best_metrics": metrics, "history": history}

    if files.is_file(path):
        with tempfile.TemporaryDirectory(prefix="klygo_report_") as directory:
            archive.extract(path, directory, overwrite=True, verbose=verbose)
            root = files.path(directory)
            children = files.list_entries(root)
            if len(children) == 1 and files.is_dir(children[0]):
                root = children[0]
            return report(root)
    return report(path)


def _count_split_boxes(images_dir: Any, labels_dir: Any) -> tuple[int, int, int]:
    """Count total images, positive images, and boxes inside a YOLO split directory."""
    image_files = files.find(images_dir, "*") if files.is_dir(images_dir) else []
    image_files = [
        p for p in image_files
        if files.is_file(p) and files.extension(p).lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    ]
    positive = 0
    total_boxes = 0
    for img_path in image_files:
        stem = files.stem(img_path)
        lbl_path = files.join(labels_dir, f"{stem}.txt")
        if files.is_file(lbl_path):
            text = str(files.load(lbl_path, verbose=False))
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            if lines:
                positive += 1
                total_boxes += len(lines)
    return len(image_files), positive, total_boxes


def partition_summary(
    source: str | PathLike[str] | Mapping[str, Any],
    *,
    format: str = "yolo",
) -> list[dict[str, Any]]:
    """Summarize image and annotation counts across dataset partitions or splits.

    Accepts a directory/archive produced by ``datasets.partition()`` or
    ``datasets.split()``, or a mapping of ``{split_name: path | Detections}``.

    Parameters
    ----------
    source : str, os.PathLike[str], or Mapping[str, Any]
        Partitioned dataset root, directory of split folders, or explicit mapping.
    format : {'yolo'}, default='yolo'
        Dataset annotation format used when scanning directories or archives.

    Returns
    -------
    list[dict[str, Any]]
        Rows containing ``split``, ``images``, ``ratio_pct``, ``positive_images``,
        ``background_images``, and ``gt_boxes``.
    """
    validators.validate_type(format, str, "format")
    if format.lower() != "yolo":
        raise ValueError("format must be 'yolo'")

    rows: list[dict[str, Any]] = []

    if isinstance(source, Mapping):
        for split_name, item in source.items():
            if isinstance(item, Detections):
                st = mining.stats(item, quality=False)
                rows.append({
                    "split": str(split_name),
                    "images": int(st.images),
                    "positive_images": int(st.images - st.empty_images),
                    "background_images": int(st.empty_images),
                    "gt_boxes": int(st.boxes),
                })
            else:
                path = files.path(item)
                info = datasets.info(path)
                img_dir = files.join(path, "images")
                lbl_dir = files.join(path, "labels")
                total, pos, boxes = _count_split_boxes(img_dir, lbl_dir)
                if total == 0:
                    total = int(info.get("total_images", 0))
                rows.append({
                    "split": str(split_name),
                    "images": int(total),
                    "positive_images": int(pos),
                    "background_images": int(total - pos),
                    "gt_boxes": int(boxes),
                })
    else:
        validators.validate_type(source, (str, PathLike), "source")
        root = files.path(source)
        if not files.exists(root):
            raise FileNotFoundError(f"source does not exist: {root}")

        if files.is_file(root) and archive.is_archive(root):
            with tempfile.TemporaryDirectory() as tmp_dir:
                archive.extract(root, tmp_dir, overwrite=True, verbose=False)
                extracted = files.path(tmp_dir)
                sub_dirs = [d for d in files.list_entries(extracted) if files.is_dir(d)]
                target_root = (
                    sub_dirs[0]
                    if not files.is_dir(extracted / "images") and len(sub_dirs) == 1
                    else extracted
                )
                return partition_summary(target_root, format=format)

        images_root = root / "images"
        if files.is_dir(images_root):
            split_dirs = [d for d in files.list_entries(images_root) if files.is_dir(d)]
            if split_dirs:
                for d in sorted(split_dirs, key=lambda p: files.name(p)):
                    split_name = files.name(d)
                    lbl_dir = root / "labels" / split_name
                    total, pos, boxes = _count_split_boxes(d, lbl_dir)
                    rows.append({
                        "split": split_name,
                        "images": int(total),
                        "positive_images": int(pos),
                        "background_images": int(total - pos),
                        "gt_boxes": int(boxes),
                    })
            else:
                total, pos, boxes = _count_split_boxes(images_root, root / "labels")
                rows.append({
                    "split": "all",
                    "images": int(total),
                    "positive_images": int(pos),
                    "background_images": int(total - pos),
                    "gt_boxes": int(boxes),
                })
        else:
            sub_dirs = sorted(
                [d for d in files.list_entries(root) if files.is_dir(d)],
                key=lambda p: files.name(p),
            )
            for d in sub_dirs:
                total, pos, boxes = _count_split_boxes(d / "images", d / "labels")
                rows.append({
                    "split": files.name(d),
                    "images": int(total),
                    "positive_images": int(pos),
                    "background_images": int(total - pos),
                    "gt_boxes": int(boxes),
                })

    total_images = sum(row["images"] for row in rows)
    for row in rows:
        row["ratio_pct"] = round((100.0 * row["images"] / total_images) if total_images else 0.0, 2)
    return rows


__all__ = ["load", "partition_summary"]
