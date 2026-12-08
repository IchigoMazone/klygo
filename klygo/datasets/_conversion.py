"""Atomic orchestration for explicit, partition-preserving conversion modes."""

from math import isfinite
from klygo import files
from ._workspace import dataset_workspace, open_dataset, write_output
from ._conversion_records import FORMATS, read
from ._conversion_writers import write


def convert_records(source, target, *, src_format, dst_format, images, annotations,
                    classes, image_ids, voc_1_based, overwrite, verbose, mode,
                    missing_labels, pixel_tolerance):
    src_format, dst_format = str(src_format).lower(), str(dst_format).lower()
    if src_format not in FORMATS or dst_format not in FORMATS or src_format == dst_format:
        raise ValueError("Conversion requires two different formats from yolo, coco, voc and tfrecord")
    if source is None:
        raise ValueError("Explicit conversion modes require a source dataset root or archive")
    if missing_labels not in {"error", "empty"}:
        raise ValueError("missing_labels must be error or empty")
    if isinstance(pixel_tolerance, bool) or not isinstance(pixel_tolerance, (int, float)) or not isfinite(pixel_tolerance) or pixel_tolerance < 0:
        raise ValueError("pixel_tolerance must be finite and non-negative")
    source, destination = files.resolve(source), files.resolve(target)
    protected = [source] + [files.resolve(path) for path in (images, annotations) if path is not None]
    if any(files.is_within(path, destination) or files.is_within(destination, path) for path in protected):
        raise ValueError("Source and target paths must not overlap")
    if files.exists(destination) and not overwrite:
        raise FileExistsError(f"Target already exists: {destination}")
    with open_dataset(source, verbose=verbose) as root:
        names, samples = read(root, src_format, classes=classes, annotations=annotations,
                              images=images, voc_1_based=voc_1_based, missing_labels=missing_labels)
        with dataset_workspace("convert-records") as workspace:
            write(samples, names, workspace, dst_format, mode=mode,
                  voc_1_based=voc_1_based, pixel_tolerance=pixel_tolerance, image_ids=image_ids)
            write_output(workspace, destination, overwrite=overwrite, verbose=verbose)
