# `datasets.convert`

```python
convert(source=None, target="", *, src_format="voc", dst_format="yolo", images=None, annotations=None, classes=None, image_ids=None, include_difficult=True, include_crowd=False, voc_1_based=False, overwrite=False, verbose=False, mode="legacy", missing_labels="error", pixel_tolerance=1e-5)
```

Convert Pascal VOC XML or COCO instances JSON object-detection annotations and source images to a flat YOLO detection dataset containing `images/`, `labels/`, and `data.yaml`.

> [!NOTE]
> For dataset layout flattening with directory trees, use [`datasets.flatten()`](flatten.md). Passing `tree` to `datasets.convert()` raises a `TypeError` explaining the migration.

### Parameters

- `source`: Root directory containing the source dataset.
- `target`: Output directory or `.zip` archive for the flat YOLO dataset.
- `src_format`: Source annotation format (`'voc'` or `'coco'`). Default is `'voc'`.
- `dst_format`: Destination format (`'yolo'`). Default is `'yolo'`.
- `images`: Optional explicit path to directory containing source images.
- `annotations`: Optional explicit path to directory of VOC XML files or path to COCO JSON file.
- `classes`: Optional list or dictionary mapping integer IDs to class names. If omitted, discovered automatically from source annotations.
- `image_ids`: Optional sequence of image stems or identifiers to convert.
- `include_difficult`: Whether to retain objects marked difficult in Pascal VOC (default `True`).
- `include_crowd`: Whether to retain annotations marked `iscrowd=1` in COCO (default `False`).
- `voc_1_based`: Whether source VOC coordinates are 1-based (default `False`).
- `overwrite`: Whether to replace an existing target (default `False`).
- `verbose`: Whether to display progress (default `False`).

### Behavior

1. **Image Byte Preservation**: Original image files are copied directly without re-encoding or compression artifacts.
2. **Negative Samples**: Images without annotations are preserved with empty `.txt` label files, retaining the negative background population.
3. **Bounding Box Normalization**: VOC pixel coordinates `[xmin, ymin, xmax, ymax]` and COCO pixel coordinates `[x, y, w, h]` are converted to normalized YOLO format `[class_id, x_center, y_center, width, height]` with values in `[0.0, 1.0]`.
4. **Sparse Category Remapping**: COCO sparse category IDs are mapped to contiguous `0..N-1` class indices.

### Example

```python
from klygo import datasets

# Convert Pascal VOC annotations
datasets.convert(
    source="voc2007_raw",
    target="voc2007_yolo",
    src_format="voc",
    classes=["dog", "cat", "car"],
)

# Convert COCO annotations
datasets.convert(
    images="coco_raw/val2017",
    annotations="coco_raw/annotations/instances_val2017.json",
    target="val2017_yolo",
    src_format="coco",
)
```

See [`examples/datasets/convert.py`](../../../examples/datasets/convert.py) and [`test/datasets/test_convert.py`](../../../test/datasets/test_convert.py).

### Validation and return value

Returns `None`. Source and destination paths must not overlap, including resolved symlinks. Missing source images, invalid dimensions, non-finite or invalid boxes, and unmapped classes raise errors before publishing output. Boxes crossing image boundaries are clipped; fully outside boxes are rejected. Crowd/difficult filtering remains controlled by the explicit options above.


## Explicit partition-preserving modes

`mode="legacy"` remains the default and keeps the flat VOC/COCO-to-YOLO behavior
above, including clipping, crowd filtering and six-decimal labels. Those legacy
repair flags do not silently modify data in the explicit modes below.

```python
from klygo import datasets

datasets.convert(
    "partitioned_yolo", "coco_dataset", src_format="yolo", dst_format="coco",
    mode="strict",
)
```

`strict`, `preserve`, and `lossy` support all 12 directed pairs among `yolo`,
`coco`, `voc`, and `tfrecord`. Readers use native annotations rather than YOLO
as an intermediate. TFRecord is limited to TensorFlow OD `tf.train.Example`
features and requires TensorFlow only when used. Image bytes are not re-encoded;
splits, background samples and unused classes are preserved.

- `strict`: reject unrepresentable supported metadata, invalid/corrupt images,
  nonfinite/out-of-bounds boxes, vocabulary/path collisions and split leakage.
- `preserve`: keep non-native metadata in versioned `klygo-conversion.json` with
  ID mappings, stable source IDs, original metadata, SHA256 and conversion audit.
  Native trainers do not consume that sidecar.
- `lossy`: permit reported metadata/precision losses and emit an audit warning.
- `missing_labels="error"` distinguishes missing labels from empty annotations;
  `"empty"` explicitly permits absent annotations as background.
- `pixel_tolerance` bounds unavoidable VOC integer / TFRecord float32 coordinate
  error. Strict/preserve reject greater errors. No clipping, resizing, EXIF
  rotation, deduplication or crowd/difficult dropping is performed automatically.
- `voc_1_based` explicitly selects 1-based inclusive versus 0-based half-open VOC
  coordinate conversion. VOC output uses integer coordinates.

Output is self-contained: YOLO images/labels per split and data.yaml; COCO
annotations/instances_SPLIT.json plus images; VOC JPEGImages/Annotations and
ImageSets/Main; TFRecord split files and label_map.pbtxt. Flat data stays
unpartitioned; no validation split is invented. Multiple ambiguous COCO JSONs
require explicit annotations. Outputs publish atomically after validation.
Same-format conversion is not provided. IDs/stems may be renamed for native
layouts; sidecar mappings preserve source identity, not annotation byte identity.

The sidecar is validated against image hashes, label counts and native class
maps when read again. A round-trip alone does not certify that a trainer reads
all metadata. See [multi-format tests](../../../test/datasets/test_convert_multiformat.py).
