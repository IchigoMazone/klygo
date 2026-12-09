# TensorFlow Object Detection: SSD MobileNet V2

Return to the [training index](README.md). This is TF OD API, distinct from
Keras with a TensorFlow engine. Use the TF 2.15.1/TF OD/tf-slim environment and
explicit compatibility patch recorded in [validation](validation.md). A current
standalone TensorFlow install is not sufficient to run the research trainer.


## Setup and dataset

| Stage | Contract |
| --- | --- |
| Input | Convert YOLO to TFRecord once; the native pipeline reads TFRecords and label_map.pbtxt. |
| Initialization and training | TF OD API train_loop; model-zoo checkpoint initialization and explicit SavedModel export. |
| Selection and artifacts | Training summaries and separate native evaluation; export uses the latest checkpoint. |

Convert into a fresh destination once, before the native training code:

```python
from klygo import datasets

datasets.convert(
    source="dataset",
    target="artifacts/datasets/detection-tfrecord",
    src_format="yolo",
    dst_format="tfrecord",
    mode="preserve",
)
```

Keep the converted dataset unchanged on resume; conversion is not part of each epoch.

## Dataset and initial weights

Prepare the [TFRecord dataset](data.md#coco-and-tfrecord-conversion), including
`train.tfrecord`, `val.tfrecord`, `test.tfrecord`, and `label_map.pbtxt`. The converter assigns
foreground IDs starting at 1; the code reads names/count from label_map.pbtxt. The model zoo archive contains
both `pipeline.config` and a full initial `checkpoint/ckpt-0`.

## Full runnable source

[TF OD native research loop](https://github.com/tensorflow/models/blob/master/research/object_detection/model_lib_v2.py).

```python
import tensorflow as tf
from google.protobuf import text_format
from object_detection import model_lib_v2, exporter_lib_v2
from object_detection.protos import pipeline_pb2
from object_detection.utils import label_map_util
from klygo import archive, files

data = files.resolve("artifacts/datasets/detection-tfrecord")
run = files.resolve("artifacts/runs/tensorflow")
cache = files.resolve("artifacts/pretrained/tfod")
files.mkdir(run)
files.mkdir(cache)
model_name = "ssd_mobilenet_v2_320x320_coco17_tpu-8"
url = (
    "https://storage.googleapis.com/download.tensorflow.org/models/object_detection/"
    f"tf2/20200711/{model_name}.tar.gz"
)
initial = cache / model_name
if not files.is_file(initial / "pipeline.config"):
    if not files.is_file(cache / f"{model_name}.tar.gz"):
        files.download(url, cache, verbose=False)
    archive.extract(cache / f"{model_name}.tar.gz", cache, verbose=False)

pipeline = pipeline_pb2.TrainEvalPipelineConfig()
with (initial / "pipeline.config").open(encoding="utf-8") as stream:
    text_format.Merge(stream.read(), pipeline)
label_map = label_map_util.get_label_map_dict(str(data / "label_map.pbtxt"))
names = {cid: label for label, cid in label_map.items()}
metadata = {"names": names}
pipeline.model.ssd.num_classes = max(names)
pipeline.train_config.batch_size = 4
pipeline.train_config.num_steps = 10000
pipeline.train_config.fine_tune_checkpoint = str(initial / "checkpoint/ckpt-0")
pipeline.train_config.fine_tune_checkpoint_type = "detection"
pipeline.train_config.fine_tune_checkpoint_version = 2
pipeline.train_input_reader.label_map_path = str(data / "label_map.pbtxt")
pipeline.train_input_reader.tf_record_input_reader.input_path[:] = [
    str(data / "train.tfrecord")
]
pipeline.eval_input_reader[0].label_map_path = str(data / "label_map.pbtxt")
pipeline.eval_input_reader[0].tf_record_input_reader.input_path[:] = [
    str(data / "val.tfrecord")
]
config_path = run / "pipeline.config"
with config_path.open("w", encoding="utf-8") as stream:
    stream.write(text_format.MessageToString(pipeline))
files.save(run / "klygo-checkpoint.json", metadata, overwrite=True, verbose=False)

strategy = tf.distribute.OneDeviceStrategy("/GPU:0")
with strategy.scope():
    model_lib_v2.train_loop(
        pipeline_config_path=str(config_path),
        model_dir=str(run),
        train_steps=pipeline.train_config.num_steps,
        use_tpu=False,
        checkpoint_every_n=100,
        record_summaries=True,
    )
exporter_lib_v2.export_inference_graph(
    input_type="image_tensor",
    pipeline_config=pipeline,
    trained_checkpoint_dir=str(run),
    output_directory=str(run / "exported"),
)
```

For CPU change the native strategy to `/CPU:0`. Set device visibility before
importing TensorFlow. For resume keep the same run/config/dataset and call the
native loop again with a larger **total** `train_steps`; it restores the latest
run checkpoint. Fine-tune initialization is used for a new run, not an optimizer
replacement during native resume. Match the SSD class count to the actual label
map and retain its IDs in the sidecar. The recipe reads this with the
[native label-map utility](https://github.com/tensorflow/models/blob/master/research/object_detection/utils/label_map_util.py).

The saved pipeline retains the model-zoo optimizer schedule. This is a fine-tuning
starting point, not a newly tuned schedule for every dataset. The Python loop
records training summaries; validation runs separately via the native evaluator.

## Resume and evaluation

TensorFlow itself has no generic training CLI. Use the native Python train_loop
above with the same model_dir/config and a larger total train_steps; it restores
the latest run checkpoint. Keep the initial fine-tuning checkpoint separate.

For native validation call the TF OD evaluator in a separate process:

```python
model_lib_v2.eval_continuously(
    pipeline_config_path=str(config_path),
    model_dir=str(run / "eval"),
    checkpoint_dir=str(run),
    wait_interval=60,
    timeout=60,
)
```

Retain evaluator TensorBoard events under the run. Re-export SavedModel after
training; native checkpoints alone are not the inference artifact. TF OD's
research checkout also has task scripts, but these are not a TensorFlow train CLI.

## Weight directory

```text
artifacts/runs/tensorflow/
  pipeline.config
  klygo-checkpoint.json
  checkpoint
  ckpt-100.index
  ckpt-100.data-00000-of-00001
  train/events.out.tfevents.*
  eval/events.out.tfevents.*
  exported/saved_model/
    saved_model.pb
    variables/variables.index
    variables/variables.data-00000-of-00001
```

## Reload and reports

```python
from klygo import models, reports

run = "artifacts/runs/tensorflow"
detector = models.load(
    "tensorflow/ssd-mobilenet-v2-320-coco", weights=run, device="gpu:0"
)
result = detector.predict("image.jpg", verbose=False)
report = reports.load(run, format="tensorflow")
print(detector.names, report["best_metrics"])
```

Klygo requires one SavedModel export with one named NHWC uint8 RGB input. Native
`ckpt-*` index/data pairs alone are for training resume, not inference loading.
Do not keep several SavedModel exports under one inference run root. Report
metrics stay missing when native events do not contain them; step-only training
does not invent epochs. Export above uses latest native checkpoint, not automatic
validation-best selection.


## Validation status

The native research API requires its isolated version/patch environment.
Historical short T4 train/export checks do not certify a full 10000-step run.
See [execution evidence](validation.md). This pass checks authored code and
contracts; it does not rerun every optional backend or establish accuracy.
