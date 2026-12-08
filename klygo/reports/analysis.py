"""Aggregate multi-seed runs, threshold audits, mining breakdowns, and rankings."""

from __future__ import annotations

from os import PathLike
from statistics import median
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from klygo import metrics as klygo_metrics, mining, postprocessing as post, validators
from klygo.models.detection.results import Detections

from .loaders import load


def _resolve_run(
    item: str | PathLike[str] | Mapping[str, Any],
    *,
    format: str = "yolo",
    best: str = "auto",
) -> dict[str, Any]:
    """Accept either a run directory path or an already-loaded run dictionary."""
    if isinstance(item, Mapping):
        if "history" in item:
            return dict(item)
        return load(item["source"], format=item.get("format", format), best=best)
    return load(item, format=format, best=best)


def aggregate_runs(
    grouped_runs: Mapping[str, Sequence[str | PathLike[str] | Mapping[str, Any]]],
    *,
    format: str = "yolo",
    best: str = "auto",
    metric_names: Sequence[str] = ("precision", "recall", "f1", "mAP50", "mAP50-95"),
    compare_pair: Optional[tuple[str, str]] = None,
) -> dict[str, Any]:
    """Aggregate multi-seed training runs into summary tables and epoch curves.

    Parameters
    ----------
    grouped_runs : Mapping[str, Sequence[str or PathLike or dict]]
        Mapping of configuration name to a sequence of run directories or loaded runs.
    format : str, default='yolo'
        Training log format used when loading run directories.
    best : str, default='auto'
        Checkpoint selection criterion passed to ``reports.load`` for run directories.
    metric_names : Sequence[str], default=('precision', 'recall', 'f1', 'mAP50', 'mAP50-95')
        Metric keys to summarize from each run's best checkpoint.
    compare_pair : tuple[str, str], optional
        Optional pair ``(first_name, second_name)`` to compute ``first - second`` deltas.

    Returns
    -------
    dict[str, Any]
        Pure-Python dictionary containing ``table``, ``per_seed``, ``groups``, and ``delta``.
    """
    from ._training_logs import FORMATS, finite

    validators.validate_type(grouped_runs, Mapping, "grouped_runs")
    validators.validate_type(format, str, "format")
    validators.validate_type(best, str, "best")
    if format not in FORMATS:
        raise ValueError(f"Unsupported training log format: {format}")
    if not grouped_runs:
        raise ValueError("grouped_runs must not be empty")

    def stats(values, digits=4):
        valid = [float(value) for value in values if finite(value)]
        return {"mean": round(float(np.mean(valid)), digits) if valid else None,
                "std": round(float(np.std(valid)), digits) if valid else None,
                "n_valid": len(valid)}

    table, per_seed, groups = [], [], {}
    for name, items in grouped_runs.items():
        if not items:
            raise ValueError(f"grouped_runs[{name!r}] must not be empty")
        runs = [_resolve_run(item, format=format, best=best) for item in items]
        axes = {run.get("config", {}).get("axis", "epoch") for run in runs}
        if len(axes) != 1:
            raise ValueError("Cannot aggregate epoch and step histories without an explicit conversion")
        axis = axes.pop()
        summary = {key: stats([run.get("best_metrics", {}).get(key) for run in runs]) for key in metric_names}
        row = {"strategy": str(name), "seeds": len(runs)}
        for key, values in summary.items():
            row.update({f"{key}_{field}": value for field, value in values.items()})
        time_stats = stats([run.get("total_time_s") for run in runs], 2)
        epoch_stats = stats([run.get("best_epoch") for run in runs], 1)
        row.update(time_mean_s=time_stats["mean"], time_std_s=time_stats["std"],
                   time_n_valid=time_stats["n_valid"], best_epoch_mean=epoch_stats["mean"])
        table.append(row)
        for run in runs:
            seed = {"strategy": str(name), "seed": run.get("config", {}).get("seed"),
                    "best_epoch": run.get("best_epoch"), "time_s": run.get("total_time_s")}
            seed.update({key: run.get("best_metrics", {}).get(key) for key in metric_names})
            per_seed.append(seed)
        points = sorted({point for run in runs for point in run.get("history", {}).get(axis, []) if finite(point)})
        keys = set().union(*(run.get("history", {}).keys() for run in runs)) - {axis}
        means, stds, counts = {axis: points}, {}, {}
        for key in sorted(keys):
            lookups = []
            for run in runs:
                history = run.get("history", {})
                coordinates, values = history.get(axis, []), history.get(key, [])
                if values and len(values) != len(coordinates):
                    raise ValueError(f"History column {key!r} is not aligned with {axis}")
                lookups.append(dict(zip(coordinates, values)))
            values = [stats([lookup.get(point) for lookup in lookups]) for point in points]
            means[key] = [value["mean"] for value in values]
            stds[key] = [value["std"] for value in values]
            counts[key] = [value["n_valid"] for value in values]
        groups[str(name)] = {"runs": runs, "axis": axis, "summary": summary,
                             "history_mean": means, "history_std": stds, "history_n_valid": counts}
    delta = {}
    if compare_pair is not None:
        first, second = compare_pair
        if first not in groups or second not in groups:
            raise ValueError("compare_pair names must exist in grouped_runs")
        compared = groups[first]["runs"] + groups[second]["runs"]
        protocols = [run.get("config", {}).get("evaluation_protocol") for run in compared]
        formats = {run.get("config", {}).get("format", format) for run in compared}
        fingerprints = [run.get("config", {}).get("dataset_sha256") for run in compared]
        if any(value != fingerprints[0] for value in fingerprints):
            raise ValueError("Compared runs must use the same dataset fingerprint")
        if any(protocol != protocols[0] for protocol in protocols) or (len(formats) > 1 and protocols[0] is None):
            raise ValueError("Cross-backend deltas require an identical explicit evaluation_protocol")
        for key in metric_names:
            left, right = groups[first]["summary"][key]["mean"], groups[second]["summary"][key]["mean"]
            if left is not None and right is not None:
                delta[key] = round(left - right, 4)
    return {"table": table, "per_seed": per_seed, "groups": groups, "delta": delta}


def _filter_by_threshold(pred: Detections, tau: float) -> Detections:
    """Return a threshold-filtered copy of Detections using klygo.postprocessing."""
    filtered = pred.copy()
    post.compose([post.threshold(tau)])(filtered)
    return filtered


def threshold_audit(
    pred_calib: Detections,
    target_calib: Detections,
    *,
    thresholds: Optional[Sequence[float]] = None,
    iou: float = 0.5,
    pred_confirm: Optional[Detections] = None,
    target_confirm: Optional[Detections] = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Sweep confidence thresholds on calibration data and select optimal ``T*``.

    Reuses ``metrics.threshold_sweep`` and ``metrics.map_score`` to compute
    Precision, Recall, F1, TP/FP/FN counts, mAP@50, and mAP@50-95 across
    thresholds, selects ``T*`` maximizing F1 (tie-breaking by higher Precision),
    and optionally verifies ``T*`` on an independent confirmation set.
    """
    validators.validate_type(pred_calib, Detections, "pred_calib")
    validators.validate_type(target_calib, Detections, "target_calib")
    validators.validate_type(verbose, bool, "verbose")
    if isinstance(iou, bool) or not isinstance(iou, (int, float)) or not (0.0 <= float(iou) <= 1.0):
        raise ValueError("iou must be a number in [0.0, 1.0]")

    grid = (
        [round(0.30 + 0.05 * i, 2) for i in range(14)]
        if thresholds is None
        else [float(t) for t in thresholds]
    )
    if not grid:
        raise ValueError("thresholds must not be empty")

    sweep_rows = klygo_metrics.threshold_sweep(
        pred_calib, target_calib, iou=iou, thresholds=grid, verbose=verbose
    )

    rows: list[dict[str, Any]] = []
    for entry in sweep_rows:
        tau = float(entry["threshold"])
        filtered = _filter_by_threshold(pred_calib, tau)
        map_res = klygo_metrics.map_score(filtered, target_calib, verbose=False)
        rows.append({
            "threshold": round(tau, 4),
            "boxes": int(entry["tp"] + entry["fp"]),
            "tp": int(entry["tp"]),
            "fp": int(entry["fp"]),
            "fn": int(entry["fn"]),
            "precision": round(float(entry["precision"]), 4),
            "recall": round(float(entry["recall"]), 4),
            "f1": round(float(entry["f1"]), 4),
            "mAP50": round(float(map_res.get("map_50") or 0.0), 4),
            "mAP50-95": round(float(map_res.get("map") or 0.0), 4),
        })

    best_row = max(rows, key=lambda r: (r["f1"], r["precision"], -r["threshold"]))
    best_tau = float(best_row["threshold"])

    comparison: dict[str, Any] = {}
    if pred_confirm is not None or target_confirm is not None:
        if pred_confirm is None or target_confirm is None:
            raise ValueError("Both pred_confirm and target_confirm must be provided")
        validators.validate_type(pred_confirm, Detections, "pred_confirm")
        validators.validate_type(target_confirm, Detections, "target_confirm")
        filtered_confirm = _filter_by_threshold(pred_confirm, best_tau)
        pr_confirm = klygo_metrics.precision_recall(filtered_confirm, target_confirm, iou=iou, verbose=verbose)
        map_confirm = klygo_metrics.map_score(filtered_confirm, target_confirm, verbose=False)
        confirm_row = {
            "threshold": best_tau,
            "boxes": int(pr_confirm["tp"] + pr_confirm["fp"]),
            "tp": int(pr_confirm["tp"]),
            "fp": int(pr_confirm["fp"]),
            "fn": int(pr_confirm["fn"]),
            "precision": round(float(pr_confirm["precision"]), 4),
            "recall": round(float(pr_confirm["recall"]), 4),
            "f1": round(float(pr_confirm["f1"]), 4),
            "mAP50": round(float(map_confirm.get("map_50") or 0.0), 4),
            "mAP50-95": round(float(map_confirm.get("map") or 0.0), 4),
        }
        comparison = {
            "calib": best_row,
            "confirm": confirm_row,
            "delta": {
                k: round(confirm_row[k] - best_row[k], 4)
                for k in ("precision", "recall", "f1", "mAP50", "mAP50-95")
            },
        }

    return {
        "rows": rows,
        "best_threshold": best_tau,
        "best_row": best_row,
        "comparison": comparison,
    }


def mining_breakdown(subsets: Mapping[str, Detections]) -> list[dict[str, Any]]:
    """Summarize positive/background split, box density, and confidence across mining subsets."""
    validators.validate_type(subsets, Mapping, "subsets")
    rows: list[dict[str, Any]] = []
    for name, subset in subsets.items():
        validators.validate_type(subset, Detections, f"subsets[{name!r}]")
        st = mining.stats(subset, quality=False, cooccurrence=False)
        pos = int(st.images - st.empty_images)
        neg = int(st.empty_images)
        scores = [float(s) for frame in subset for s in frame.scores if s is not None]
        rows.append({
            "strategy": str(name),
            "images": int(st.images),
            "positive_images": pos,
            "positive_pct": round((100.0 * pos / st.images) if st.images else 0.0, 2),
            "background_images": neg,
            "background_pct": round((100.0 * neg / st.images) if st.images else 0.0, 2),
            "boxes": int(st.boxes),
            "boxes_per_positive": round((st.boxes / pos) if pos else 0.0, 2),
            "mean_conf": round(float(np.mean(scores)) if scores else 0.0, 4),
            "median_conf": round(float(median(scores)) if scores else 0.0, 4),
        })
    return rows


__all__ = [
    "aggregate_runs",
    "threshold_audit",
    "mining_breakdown",
]
