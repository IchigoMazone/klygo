"""Internal utilities, shared report base, and common feature extractors for mining.

This module provides private helper functions and data structures shared
across the public mining submodules (`analysis`, `curation`, `duplicates`).
"""

from __future__ import annotations

from klygo.utils.progress import _iter_progress

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import os
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np
from PIL import Image

from klygo import files, media, preprocessing, validators
from klygo.models.detection.results import Detections


def _require(data: Detections) -> None:
    """Validate that input data is a materialized Detections collection.

    Parameters
    ----------
    data : Detections
        Detection dataset to validate.

    Raises
    ------
    TypeError
        If `data` is not an instance of `Detections`.
    ValueError
        If `data` is a lazy stream rather than a materialized collection.
    """
    validators.validate_type(data, Detections, "data")
    if data.is_stream:
        raise ValueError("mining requires materialized Detections")


def _image(frame: Any) -> Any:
    """Load and return the underlying LazyImage for a single frame.

    Parameters
    ----------
    frame : Detection
        Single detection frame containing a source path.

    Returns
    -------
    LazyImage
        Loaded image wrapper ready for conversion.

    Raises
    ------
    RuntimeError
        If `source_path` is missing or None.
    """
    if frame.source_path is None:
        raise RuntimeError("image pixels are unavailable because source_path is missing")
    return media.load(frame.source_path, verbose=False)[0]


def _subset(data: Detections, indices: Sequence[int], operation: str) -> Detections:
    """Construct an independent Detections subset preserving collection metadata.

    Parameters
    ----------
    data : Detections
        Original detection collection.
    indices : Sequence[int]
        Positional indices of frames to retain.
    operation : str
        Descriptive mining operation name recorded in result metadata.

    Returns
    -------
    Detections
        Independent collection containing only the selected frames.
    """
    metadata = dict(data.metadata)
    metadata["mining"] = {
        "operation": operation,
        "selected": len(indices),
        "total": len(data),
    }

    result = Detections(
        [data[index] for index in indices],
        metadata=metadata,
        names=data.names,
        packed=data.is_packed,
    )

    # Maintain array backend and device consistency for empty subsets
    if not indices:
        result.astype(data.dtype)
        if data.device.startswith("cuda"):
            result.cuda(int(data.device.split(":", 1)[1]))

    return result


def _normalize(values: Sequence[float]) -> list[float]:
    """Perform min-max normalization mapping numeric values to [0.0, 1.0].

    Parameters
    ----------
    values : Sequence[float]
        Sequence of numbers to scale.

    Returns
    -------
    list[float]
        Normalized values in [0.0, 1.0].
    """
    if not values:
        return []

    low, high = min(values), max(values)
    if high <= low:
        return [1.0 if high > 0 else 0.0 for _ in values]

    return [(float(value) - low) / (high - low) for value in values]


def _pil_rgb(frame: Any) -> Image.Image:
    """Return an RGB PIL image for a frame without redundant copying."""
    source = getattr(frame, "_source", None)
    if isinstance(source, Image.Image):
        return source if source.mode == "RGB" else source.convert("RGB")
    return _image(frame).to_pil(cache=False).convert("RGB")


def _quality(
    data: Detections,
    verbose: bool = False,
    *,
    ignore_errors: bool = False,
) -> list[Optional[dict[str, float]]]:
    """Compute six classical image-quality metrics for every frame in a dataset.

    Calculates brightness, contrast, sharpness, entropy, noise, and exposure
    using lazy transforms from `klygo.preprocessing`.

    Parameters
    ----------
    data : Detections
        Materialized detection collection.
    verbose : bool, default=False
        Display throttled progress for image quality evaluation.
    ignore_errors : bool, default=False
        When True, return None for frames whose image cannot be read or decoded
        instead of raising an exception.

    Returns
    -------
    list[dict[str, float] | None]
        Per-frame dictionary of computed metric scores, or None when skipped.
    """
    metrics = {
        "brightness": preprocessing.brightness_score(),
        "contrast": preprocessing.contrast_score(),
        "sharpness": preprocessing.sharpness_score(),
        "entropy": preprocessing.entropy_score(),
        "noise": preprocessing.noise_score(),
        "exposure": preprocessing.exposure_score(),
    }

    def _score_one(frame: Any) -> Optional[dict[str, float]]:
        try:
            image = _pil_rgb(frame)
            return {name: float(metric(image)) for name, metric in metrics.items()}
        except (OSError, RuntimeError, ValueError, cv2.error):
            if ignore_errors:
                return None
            raise

    if len(data) >= 16 and not verbose:
        workers = min(8, os.cpu_count() or 4, len(data))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_score_one, data))

    return [_score_one(frame) for frame in _iter_progress(data, verbose, "Image quality")]


def _save_report(report: "_Report", path: Any) -> Any:
    """Serialize a report to disk in JSON, Markdown, or CSV format.

    Parameters
    ----------
    report : _Report
        Report dataclass instance to save.
    path : str or os.PathLike[str]
        Target file path ending with `.json`, `.md`, or `.csv`.

    Returns
    -------
    pathlib.Path
        Resolved destination path.

    Raises
    ------
    ValueError
        If the file extension is not `.json`, `.md`, or `.csv`.
    """
    suffix = files.extension(path).lower()
    if suffix == ".json":
        value: Any = report.to_dict()
    elif suffix == ".md":
        value = report._markdown()
    elif suffix == ".csv":
        value = report._rows()
    else:
        raise ValueError("report path must end with .json, .md, or .csv")

    return files.save(path, value, overwrite=True, verbose=False)


class _Report:
    """Abstract base class providing shared serialization and rich terminal display.

    All report dataclasses (`MiningStats`, `MiningScores`, `DuplicateReport`,
    `ClusterResult`, `MiningComparison`) inherit from this class.
    """

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary representation of the report.

        Returns
        -------
        dict[str, Any]
            Dictionary containing all fields formatted for serialization.
        """
        return asdict(self)  # type: ignore[arg-type]

    def save(self, path: Any) -> None:
        """Save the report to disk as JSON, Markdown, or CSV.

        Parameters
        ----------
        path : str or os.PathLike[str]
            Target destination path. The file extension (`.json`, `.md`, `.csv`)
            determines the serialization format.

        Returns
        -------
        None
        """
        _save_report(self, path)

    def _rows(self) -> list[dict[str, Any]]:
        """Return tabular rows for CSV serialization."""
        return [{"metric": key, "value": value} for key, value in self.to_dict().items()]

    def _markdown(self) -> str:
        """Generate a GitHub Flavored Markdown table representing the report."""
        rows = self._rows()
        columns = list(rows[0]) if rows else ["metric", "value"]

        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        lines.extend(
            "| " + " | ".join(str(row.get(column, "")) for column in columns) + " |"
            for row in rows
        )
        return "\n".join(lines) + "\n"


class _UnionFind:
    """Disjoint Set Union (Union-Find) with path compression for grouping items."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        """Find the root representative of the set containing `value`."""
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, first: int, second: int) -> None:
        """Merge the sets containing `first` and `second`."""
        root_a, root_b = self.find(first), self.find(second)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def _phash(frame: Any) -> tuple[str, np.ndarray]:
    """Calculate 64-bit perceptual hash (pHash) for an image frame.

    Converts image to 32x32 grayscale, computes 2D Discrete Cosine Transform (DCT),
    and thresholds the low-frequency 8x8 DCT coefficients against their median.

    Parameters
    ----------
    frame : Detection
        Detection frame containing source pixels.

    Returns
    -------
    tuple[str, np.ndarray]
        Binary hash string and boolean NumPy array of 63 bits.
    """
    array = np.asarray(
        _image(frame).to_pil().convert("L").resize((32, 32)),
        dtype=np.float32,
    )
    low = cv2.dct(array)[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    return "".join("1" if value else "0" for value in bits), bits


def _feature_matrix(data: Detections, features: tuple[str, ...], verbose: bool = False) -> np.ndarray:
    """Extract and standardize a multi-modal feature matrix across all images.

    Supports combining HSV color histograms, HOG gradient descriptors, image
    quality metrics, bounding box geometries, and class indicator flags.

    Parameters
    ----------
    data : Detections
        Materialized detection collection.
    features : tuple of str
        Features to extract, chosen from {'histogram', 'hog', 'quality', 'boxes', 'classes'}.

    Returns
    -------
    np.ndarray
        Standardized (z-score normalized) 2D array of shape `(N, D)`.
    """
    allowed = {"histogram", "hog", "quality", "boxes", "classes"}
    if not features or set(features) - allowed:
        raise ValueError("features must use histogram, hog, quality, boxes, or classes")

    quality_metrics = (
        [
            preprocessing.brightness_score(),
            preprocessing.contrast_score(),
            preprocessing.sharpness_score(),
            preprocessing.entropy_score(),
            preprocessing.noise_score(),
            preprocessing.exposure_score(),
        ]
        if "quality" in features
        else []
    )

    labels = [data.names[key] for key in sorted(data.names)]
    needs_pixels = bool({"histogram", "hog", "quality"} & set(features))
    needs_resized = "histogram" in features or "hog" in features
    cell_offsets = np.arange(64, dtype=np.int32)[:, None] * 9

    def _extract_one(frame: Any) -> np.ndarray:
        pil_image = _pil_rgb(frame) if needs_pixels else None
        resized = (
            cv2.resize(np.asarray(pil_image), (64, 64))
            if needs_resized and pil_image is not None
            else None
        )
        parts: list[np.ndarray] = []

        # 1. HSV Color Histogram (64 bins)
        if "histogram" in features and resized is not None:
            hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).ravel()
            parts.append(cv2.normalize(hist, None).ravel())

        # 2. Histogram of Oriented Gradients (HOG) (576 features: 64 cells x 9 bins)
        if "hog" in features and resized is not None:
            gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
            angle %= 180.0

            bins = np.clip((angle / 20.0).astype(np.int32), 0, 8)
            cell_bins = bins.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
            cell_mags = magnitude.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64)
            flat_idx = (cell_offsets + cell_bins).ravel()
            parts.append(np.bincount(flat_idx, weights=cell_mags.ravel(), minlength=576).astype(np.float32))

        # 3. Quality Metrics (6 features)
        if "quality" in features and pil_image is not None:
            parts.append(
                np.asarray([metric(pil_image) for metric in quality_metrics], dtype=np.float32)
            )

        # 4. Box Statistics (box count, mean area, max area) (3 features)
        if "boxes" in features:
            width, height = frame.image_size
            areas = [box.width * box.height / (width * height) for box in frame]
            parts.append(
                np.asarray(
                    [
                        len(frame),
                        np.mean(areas) if areas else 0.0,
                        max(areas, default=0.0),
                    ],
                    dtype=np.float32,
                )
            )

        # 5. Class Presence Flags (C features)
        if "classes" in features:
            present = set(frame.labels)
            parts.append(np.asarray([label in present for label in labels], dtype=np.float32))

        return np.concatenate(parts).astype(np.float32)

    if len(data) >= 16 and not verbose:
        workers = min(8, os.cpu_count() or 4, len(data))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_extract_one, data))
    else:
        rows = [_extract_one(frame) for frame in _iter_progress(data, verbose, "Extracting features")]

    matrix = np.vstack(rows)

    # Standardize feature matrix with zero-variance protection
    deviation = matrix.std(axis=0)
    deviation[deviation == 0] = 1.0
    return (matrix - matrix.mean(axis=0)) / deviation


def _class_filter(data: Detections, classes: Sequence[str], match: str, verbose: bool = False) -> list[int]:
    """Filter frame indices matching class criteria.

    Parameters
    ----------
    data : Detections
        Source collection.
    classes : Sequence[str]
        Target class names to filter by.
    match : {'any', 'all', 'only', 'exclude'}
        Matching mode.

    Returns
    -------
    list[int]
        Selected frame indices.
    """
    requested = set(classes)
    known = set(data.names.values())
    unknown = requested - known
    if unknown:
        raise ValueError(f"unknown classes: {sorted(unknown)}")

    if match not in {"any", "all", "only", "exclude"}:
        raise ValueError("match must be 'any', 'all', 'only', or 'exclude'")

    selected = []
    for index, frame in enumerate(_iter_progress(data, verbose, "Filtering classes")):
        present = set(frame.labels)
        accepted = bool(present & requested) if match == "any" else requested <= present
        if match == "only":
            accepted = bool(present) and present <= requested
        elif match == "exclude":
            accepted = not bool(present & requested)
        if accepted:
            selected.append(index)

    return selected


def _quota(
    data: Detections,
    quotas: Mapping[str, int],
    limit: Optional[int],
    *,
    count_by: str = "images",
    seed: Optional[int] = None,
    verbose: bool = False,
    repeat_rounds: bool = False,
) -> list[int]:
    """Greedily select frames to fulfill specified per-class target quotas.

    Parameters
    ----------
    data : Detections
        Source dataset.
    quotas : Mapping[str, int]
        Desired target count per class name.
    limit : int, optional
        Maximum total images to select.
    count_by : {'images', 'boxes'}, default='images'
        Whether quota targets count total images containing the class or total boxes.

    Returns
    -------
    list[int]
        Indices of chosen frames in deterministic order.
    """
    known = set(data.names.values())
    unknown = set(quotas) - known
    if unknown:
        raise ValueError(f"unknown classes: {sorted(unknown)}")

    if any(value < 0 for value in quotas.values()):
        raise ValueError("class quotas must be non-negative")

    counts: Counter[str] = Counter()
    remaining = set(range(len(data)))
    chosen: list[int] = []
    active_quotas = dict(quotas)
    tie_ranks = (
        np.random.default_rng(seed).permutation(len(data)).tolist()
        if seed is not None and len(data) > 0
        else None
    )

    def contribution(index: int) -> Counter[str]:
        return (
            Counter(data[index].labels)
            if count_by == "boxes"
            else Counter(set(data[index].labels))
        )

    for _ in _iter_progress(range(len(data) if limit is None else min(len(data), limit)), verbose, "Selecting class quotas"):
        if not remaining:
            break
        deficits = {label: max(0, target - counts[label]) for label, target in active_quotas.items()}
        if not any(deficits.values()):
            if not repeat_rounds:
                break
            active_quotas = {label: target + 1 for label, target in active_quotas.items()}
            deficits = {label: max(0, target - counts[label]) for label, target in active_quotas.items()}

        # Greedily pick the candidate maximizing deficit fulfillment
        candidate = max(
            remaining,
            key=lambda index: (
                sum(min(deficits.get(label, 0), amount) for label, amount in contribution(index).items()),
                -(tie_ranks[index] if tie_ranks is not None else index),
            ),
        )

        values = contribution(candidate)
        gain = sum(min(deficits.get(label, 0), amount) for label, amount in values.items())
        if gain <= 0:
            if not repeat_rounds:
                break
            remaining_labels = {lbl for idx in remaining for lbl in data[idx].labels}
            if remaining_labels:
                for lbl in remaining_labels:
                    active_quotas[lbl] = max(active_quotas.get(lbl, 0), counts[lbl]) + 1
                deficits = {label: max(0, target - counts[label]) for label, target in active_quotas.items()}
                candidate = max(
                    remaining,
                    key=lambda index: (
                        sum(min(deficits.get(label, 0), amount) for label, amount in contribution(index).items()),
                        -(tie_ranks[index] if tie_ranks is not None else index),
                    ),
                )
                values = contribution(candidate)
            else:
                candidate = min(remaining, key=lambda idx: tie_ranks[idx] if tie_ranks is not None else idx)
                values = Counter()

        chosen.append(candidate)
        counts.update(values)
        remaining.remove(candidate)

    return sorted(chosen)
