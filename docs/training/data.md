# Training datasets and class IDs

Return to the [training index](README.md). Use disjoint train, validation and test
splits. Choose checkpoints on validation; use test only after model selection.
Examples below use `red_object` and `green_object`; replace them consistently in
annotations, label maps and model heads when using another dataset.

## YOLO dataset

```text
artifacts/datasets/detection/
  data.yaml
  images/train/   images/val/   images/test/
  labels/train/   labels/val/   labels/test/
```

```yaml
path: .
train: images/train
val: images/val
test: images/test
names:
  0: red_object
  1: green_object
```

Each label row is `class_id center_x center_y width height`, normalized to the
image. Empty label files represent background images. Missing files are errors
unless explicitly allowed. The repository Torch, Torchvision, HF, Keras and
Ultralytics examples use this layout. RF-DETR's native YOLO loader also accepts
it in releases supporting `dataset_file="yolo"`.

A small deterministic execution fixture can be created once in a fresh directory:

```python
from examples.training.make_smoke_dataset import make_dataset

make_dataset("artifacts/datasets/detection")
```

This fixture is for smoke execution, not accuracy or convergence. Real datasets
can use Klygo's [partition API](../datasets/api/partition.md).

## COCO and TFRecord conversion

Use the existing public converter instead of rewriting annotation readers:

```python
from klygo import datasets

# Run in the appropriate environment; TFRecord export requires TensorFlow.
datasets.convert(
    "artifacts/datasets/detection",
    "artifacts/datasets/detection-coco",
    src_format="yolo", dst_format="coco", mode="preserve",
)
datasets.convert(
    "artifacts/datasets/detection",
    "artifacts/datasets/detection-tfrecord",
    src_format="yolo", dst_format="tfrecord", mode="preserve",
)
```

```text
detection-coco/
  images/train/   images/val/   images/test/
  annotations/instances_train.json
  annotations/instances_val.json
  annotations/instances_test.json
  klygo-conversion.json

detection-tfrecord/
  train.tfrecord
  val.tfrecord
  test.tfrecord
  label_map.pbtxt
  klygo-conversion.json
```

COCO `file_name` includes the split, such as `train/sample_0.png`. Therefore the
image root passed to MMDetection/Detectron2/Paddle is `images/`, not
`images/train/`. The converter writes COCO and TFRecord foreground IDs starting
at one. Read `klygo-conversion.json` and the output category/label map when
checking IDs; do not assume the original YOLO IDs survived unchanged.

Torchvision likewise uses a reserved background slot and the example offsets
YOLO foreground IDs by one. MMDetection/Detectron2 map COCO categories into their
native contiguous model classes. RF-DETR's YOLO recipe keeps zero-based classes.
TensorFlow names use the label-map IDs directly.

See [convert](../datasets/api/convert.md) for lossy/strict policies. Do not run
conversion repeatedly into a populated destination or overwrite training data
while resuming an experiment.
