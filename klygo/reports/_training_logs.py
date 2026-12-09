"""Native training-log readers and shared report normalization (no training API)."""

from __future__ import annotations

import math
from collections import defaultdict
from klygo import files

FORMATS = {"yolo", "mmdet", "super_gradients", "rfdetr", "transformers", "keras",
           "tensorflow", "paddledet", "detectron2", "torch"}
ALIASES = {
    "valid_map@0.50": "mAP50", "valid_map@0.50:0.95": "mAP50-95",
    "train_ppyoloeloss/loss": "train/loss", "valid_ppyoloeloss/loss": "val/loss",
    "Loss/total_loss": "train/loss",
    "metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50-95",
    "coco/bbox_mAP": "mAP50-95", "coco/bbox_mAP_50": "mAP50",
    "bbox/AP": "mAP50-95", "bbox/AP50": "mAP50",
    "eval_map": "mAP50-95", "eval_map_50": "mAP50", "map": "mAP50-95",
    "val/mAP_50_95": "mAP50-95", "val/mAP_50": "mAP50",
    "map_50": "mAP50", "mAP@0.50:0.95": "mAP50-95", "mAP@0.50": "mAP50",
    "DetectionBoxes_Precision/mAP": "mAP50-95",
    "bbox-mAP": "mAP50-95", "bbox-mAP50": "mAP50",
    "DetectionBoxes_Precision/mAP@.50IOU": "mAP50",
    "loss": "train/loss", "val_loss": "val/loss", "eval_loss": "val/loss",
    "learning_rate": "lr/pg0", "lr": "lr/pg0", "iteration": "step", "iter": "step",
}


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return value.strip() or None if isinstance(value, str) else value
    if not math.isfinite(parsed):
        return None
    return int(parsed) if parsed.is_integer() else parsed


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _events(root, format):
    rows = defaultdict(dict)
    paths = files.find(root, "*tfevents*", recursive=True)
    if not paths:
        raise FileNotFoundError(f"No TensorBoard events found in {root}")
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError as exc:
        raise ImportError("Reading native event logs requires tensorboard") from exc
    for path in paths:
        accumulator = EventAccumulator(str(path), size_guidance={"scalars": 0, "tensors": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            if format == "super_gradients" and tag.startswith("System/"):
                continue
            for event in accumulator.Scalars(tag):
                rows[event.step].update({"step": event.step, tag: event.value})
        for tag in accumulator.Tags().get("tensors", []):
            if format == "super_gradients" and tag.startswith("System/"):
                continue
            from tensorboard.util.tensor_util import make_ndarray
            for event in accumulator.Tensors(tag):
                array = make_ndarray(event.tensor_proto)
                if array.size == 1 and array.dtype.kind in "iuf":
                    rows[event.step].update({"step": event.step, tag: float(array.reshape(-1)[0])})
    return [rows[key] for key in sorted(rows)]


def read(root, format):
    root = files.path(root)
    config = {}
    for name in ("args.yaml", "config.yaml", "config.json", "training_manifest.json", "training_config.json"):
        path = root / name
        if files.is_file(path):
            content = files.load(path, verbose=False)
            if isinstance(content, dict):
                config.update(content)
    if format == "transformers":
        path = root / "trainer_state.json"
        state = files.load(path, verbose=False)
        config["native_best_checkpoint"] = state.get("best_model_checkpoint")
        return state.get("log_history", []), config
    if format in {"mmdet", "detectron2", "rfdetr"}:
        names = {"mmdet": ["vis_data/scalars.json", "scalars.json"],
                 "detectron2": ["metrics.json"], "rfdetr": ["log.txt", "log.json"]}[format]
        paths = [root / name for name in names if files.is_file(root / name)]
        if format == "mmdet" and not paths:
            paths = sorted(files.find(root, "scalars.json", recursive=True))
        if paths:
            import json
            rows = []
            for path in paths:
                with path.open("r", encoding="utf-8") as stream:
                    rows.extend(json.loads(line) for line in stream if line.strip())
            for row in rows:
                if "test_coco_eval_bbox" in row:
                    values = row["test_coco_eval_bbox"]
                    if len(values) >= 2:
                        row.update({"mAP50-95": values[0], "mAP50": values[1]})
            if format == "rfdetr":
                config["native_epoch_base"] = 0
            return rows, config
    if format == "paddledet":
        paths = files.find(root, "vdlrecords*", recursive=True)
        if paths:
            try:
                from visualdl import LogReader
            except ImportError as exc:
                raise ImportError("Reading PaddleDetection VisualDL logs requires visualdl") from exc
            rows = defaultdict(dict)
            for path in sorted(paths):
                reader = LogReader(file_path=str(path))
                for tag in reader.get_tags().get("scalar", []):
                    for event in reader.get_data("scalar", tag):
                        rows[event.id].update({"step": event.id, tag: event.value})
            return [rows[key] for key in sorted(rows)], config
    csv_names = {"keras": ("history.csv", "results.csv"),
                 "rfdetr": ("metrics.csv", "results.csv")}.get(format, ("results.csv",))
    for name in csv_names:
        path = root / name
        if files.is_file(path):
            if format in {"keras", "rfdetr"}:
                config["native_epoch_base"] = 0
            return files.load(path, verbose=False), config
    if format in {"super_gradients", "tensorflow", "keras"}:
        return _events(root, format), config
    raise FileNotFoundError(f"No supported {format} training artifact found in {root}")


def normalize(raw_rows, config, format, best, mode):
    rows, missing_columns = [], []
    runtime = None
    for raw in raw_rows:
        row, missing = {}, set()
        for key, value in raw.items():
            key = str(key).strip()
            absent = value is None or isinstance(value, str) and not value.strip()
            if absent:
                missing.add(key)
            value = number(value)
            if isinstance(value, (list, dict)):
                continue
            row[key] = value
            alias = ALIASES.get(key)
            if alias:
                if absent:
                    missing.add(alias)
                row[alias] = value / 100 if format == "detectron2" and key in {"bbox/AP", "bbox/AP50"} and finite(value) else value
        if config.get("native_epoch_base") == 0 and finite(row.get("epoch")):
            row["native_epoch"] = row["epoch"]
            row["epoch"] += 1
        if finite(row.get("train_runtime")):
            runtime = row["train_runtime"]
        if format == "yolo" or config.get("precision_recall_same_protocol") is True:
            p, r = row.get("precision"), row.get("recall")
            if "f1" not in row and finite(p) and finite(r):
                row["f1"] = 2 * p * r / (p + r) if p + r else 0.0
        if finite(row.get("epoch")) or finite(row.get("step")):
            rows.append(row)
            missing_columns.append(missing)
    if not rows:
        raise ValueError("Training logs contain no finite epoch or step coordinates")
    axis = "epoch" if all(finite(row.get("epoch")) for row in rows) else "step"
    if any(not finite(row.get(axis)) for row in rows):
        raise ValueError("Training records mix epoch-only and step-only axes")
    merged = defaultdict(dict)
    for row, missing in zip(rows, missing_columns, strict=True):
        point = merged[row[axis]]
        # Native wide CSV rows leave unrelated metrics blank. A later blank
        # must not erase an observation; an explicit NaN still overwrites it.
        point.update({key: value for key, value in row.items() if key not in missing or key not in point})
    rows = [merged[value] for value in sorted(merged)]
    keys = sorted(set().union(*(row.keys() for row in rows)))
    history = {key: [row.get(key) for row in rows] for key in keys}
    chosen = best
    if best == "auto" and format == "torch" and config.get("trainer") == "klygo.training.torch":
        chosen = config.get("monitor") or "last"
        if mode == "auto":
            mode = config.get("mode") or "auto"
    if chosen == "auto":
        chosen = next((key for key in ("mAP50-95", "mAP50") if any(finite(row.get(key)) for row in rows)), "last")
    if chosen == "last":
        selected = rows[-1]
        config["selection_reason"] = "last record" if best == "last" else "No finite AP metric; last record fallback"
    else:
        candidates = [row for row in rows if finite(row.get(chosen))]
        if not candidates:
            raise ValueError(f"No finite observations for selection metric: {chosen}")
        minimize = mode == "min" or (mode == "auto" and "loss" in chosen.lower())
        selected = (min if minimize else max)(candidates, key=lambda row: row[chosen])
        config["selection_reason"] = f"{'min' if minimize else 'max'} {chosen}"
    config.update({"format": format, "axis": axis, "selection_metric": chosen,
                   "best_step": selected.get("step")})
    if runtime is None:
        times = [row.get("time") for row in rows if finite(row.get("time"))]
        if times and format in {"yolo", "torch"}:
            runtime = times[-1]
    metrics = {key: value for key, value in selected.items() if finite(value) and key not in {"epoch", "step", "time", "iteration", "iter"}}
    return config, selected.get("epoch"), runtime, metrics, history
