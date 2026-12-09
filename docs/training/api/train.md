# `training.torch.train`

```python
train(model, train_loader, optimizer, *, val_loader=None, criterion=None,
      scheduler=None, metadata=None, train_step=None, validation_step=None,
      epochs=100, device="auto", amp=False, patience=20, monitor=None,
      mode=None, clip_grad=None, seed=42, resume=None,
      output="runs/train", verbose=True)
```

The single public Torch training function accepts an existing `torch.nn.Module`,
re-iterable loader and one native optimizer. It owns ordinary optimization,
checkpointing and logging. Data, model architecture, losses and task evaluators
belong to the caller. No BaseTrainer, hook hierarchy or multi-backend trainer is
introduced. Importing `klygo.training` does not import Torch; calling train does.
Torchvision is required only for its models or the existing detection recipe.

## Default supervised use

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from klygo import training

torch.manual_seed(42)  # Before model/data construction, not only inside train.
inputs = torch.randn(17, 3)
targets = (inputs.sum(dim=1) > 0).long()
loader = DataLoader(TensorDataset(inputs, targets), batch_size=4)
model = torch.nn.Linear(3, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
report = training.torch.train(
    model, loader, optimizer, val_loader=loader,
    criterion=torch.nn.CrossEntropyLoss(), epochs=5,
    monitor="loss", mode="min", device="cpu",
    output="artifacts/runs/classifier",
)
```

This tiny same-data train/validation example checks execution only. Real training
uses independent train/validation/test splits. The default step expects
`(inputs, targets)` and calls `criterion(model(inputs), targets)`. Classification,
regression and dense segmentation work when the model/loss accept that contract.
A loss must be a finite scalar Tensor connected to autograd.

## Parameters and ownership

| Parameter | Contract |
| --- | --- |
| model | Native caller-built Module; distributed/DataParallel models are rejected. |
| train_loader | Re-iterable batches. Empty or one-shot iterators fail clearly. |
| optimizer | One native optimizer referencing unique parameters of model; partial/frozen-model optimization is allowed when some references train. |
| val_loader | Optional full validation input. A custom evaluator receives this exact loader. |
| criterion | Callable loss for default steps; optional with custom task callbacks. Module criteria move to device. |
| scheduler | Ordinary native epoch scheduler or ReduceLROnPlateau. Must reference optimizer. OneCycleLR/CyclicLR and custom per-update schedulers are unsupported. |
| metadata | Optional model description only; see below. |
| train_step | Custom batch callback returning mandatory loss and optional scalar metrics/count. |
| validation_step | Full-loader callback returning scalar metrics. Requires val_loader. |
| epochs | Positive total target, including resumed epochs. |
| device | `auto` selects CUDA when available, else CPU; native device strings/torch.device are accepted. |
| amp | Boolean; CUDA float16 + GradScaler or CPU bfloat16 without scaling. Other AMP devices fail clearly. |
| patience | Positive count of non-improving epochs; None disables stopping. Restored stale count carries through resume. |
| monitor | Exact metric key, or None/loss to prefer val/loss then train/loss. |
| mode | min/max. Loss infers min; known accuracy/AP/precision/recall/F1 infer max. Other metrics require an explicit direction. |
| clip_grad | Optional positive finite norm bound, applied after AMP unscale. |
| seed | Integer in [0, 2**32-1]. Seeds training-process Python/NumPy/Torch RNG, not previously constructed weights or private loader generators. |
| resume | Trusted full native checkpoint plus matching original run metadata/history. |
| output | Empty/new run directory, or the matching resumed run. Different runs are rejected. |
| verbose | Print one completed-epoch line; CSV/log/checkpoints remain enabled when False. |

Construct model and optimizer compatibly with the resolved device. If moving a
model replaces Parameter objects, construct the optimizer after placement; stale
optimizer references are rejected. Custom objects in batches remain caller-owned.
Do not concurrently reseed, train or modify global backend policy in another
thread of this process. Use independent processes and output directories for
independent training runs. This API does not add inference thread-safety wrappers.

## Custom loss and task callbacks

```python
def train_step(model, batch, *, criterion, device):
    images, targets = batch
    predictions = model(images)
    box = criterion["box"](predictions, targets)
    classification = criterion["classification"](predictions, targets)
    return {
        "loss": 5.0 * box + classification,
        "box_loss": box,
        "class_loss": classification,
        "num_samples": len(images),
    }
```

The trainer recursively moves tensor leaves in dictionaries, sequences and named
tuples, then invokes the step under autocast. It zeroes gradients, backpropagates
only `loss`, optionally clips and steps the optimizer. Callbacks must not call
backward/optimizer.step/scheduler.step themselves. Auxiliary metrics can be
scalar Tensors or numbers; None records an unavailable statistic. `num_samples`
is reserved for a positive integer aggregation weight and is not a logged metric.
Metric names must not collide with epoch/step/time, val/* or lr/* coordinates.

Default losses are treated as batch means and weighted by the first input
Tensor's leading dimension. Custom callbacks default to equal weights per batch;
supply num_samples for sample-weighted means across unequal batches. Sum-reduced
criteria require an explicit normalization/count policy in a custom step.
A single aggregate mean does not imply every task-specific statistic is additive.

Torchvision detection uses its native loss dictionary:

```python
def detection_step(model, batch, *, criterion, device):
    images, targets = batch
    losses = model(list(images), list(targets))
    return {**losses, "loss": sum(losses.values()), "num_samples": len(images)}
```

For detection pass a full-set evaluator through validation_step; the trainer's
default supervised validation is not suitable for a detector that returns
inference predictions in eval mode. Compute AP across the entire dataset, not by
averaging per-batch AP. The [detection recipe](../torch.md) builds the native
model/loaders and delegates to this API.

## Full-loader validation and custom monitor

```python
def validate(model, loader, *, criterion, device):
    correct = samples = 0
    for inputs, targets in loader:
        predictions = model(inputs.to(device))
        correct += int((predictions.argmax(1) == targets.to(device)).sum())
        samples += len(targets)
    return {"accuracy": correct / samples}
```

Validation is called once per epoch under eval mode and no_grad. The custom
callback owns transfer and optional autocast for its entire loader; the default
validation uses the trainer's transfer/AMP path. Each new epoch switches back to
train. The caller's original train/eval mode is restored on exit, including errors.
Training metrics are logged as train/NAME; default validation loss is val/loss;
other validation keys such as accuracy or mAP50-95 retain their exact names.
Missing/nonfinite monitored metrics fail before checkpoint selection.

ReduceLROnPlateau receives the monitored score and must have the same min/max mode.
Other supported schedulers step once after training/validation each epoch. Schedules
intended per optimizer update are not guessed or silently adapted.

## Model metadata and native checkpoints

```python
metadata = {
    "model_id": "torch/tiny-yolov2-voc",
    "backend": "torch",
    "task": "Object-Detection",
    "names": {0: "red_object", 1: "green_object"},
    "model_config": {"anchors": [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]],
                     "num_classes": 2},
    "preprocessing": {"image_size": 416},
}
```

Use the actual model's anchors/config; this example is a metadata shape, not a
claim that arbitrary anchors reproduce pretrained weights. Metadata fields are
finite JSON-serializable descriptions. Unknown/trainer-owned keys and execution
flags such as native/stream/packed are rejected. Metadata never executes transforms.
Recognized fields flatten into the existing checkpoint, not a new nested wrapper.

Each full checkpoint retains format_version=1, backend/task, state_dict,
provided model metadata, epoch/global_step, optimizer/scheduler/scaler, process and
loader/sampler generator RNG, config, metrics, best_metrics, best_epoch,
early_stopping and cumulative training_time. `weights_only=True` is used for
loading; load only trusted checkpoints even with that restriction.

Registered architecture metadata enables existing `models.load(ID, weights=run)`
reload. Explicit class_names/model_config/image_size load overrides retain their
existing precedence over checkpoint settings, then native defaults. An arbitrary
custom graph can resume with a caller-created compatible model but cannot be
reconstructed automatically from a metadata name alone.

## Output and resume

```text
artifacts/runs/classifier/
  args.yaml
  results.csv
  train.log
  tensorboard/                  # optional, created when TensorBoard is installed
  weights/best.pth
  weights/last.pth
```

```python
report = training.torch.train(
    model, loader, optimizer, val_loader=loader,
    criterion=torch.nn.CrossEntropyLoss(), epochs=10,
    output="artifacts/runs/classifier",
    resume="artifacts/runs/classifier/weights/last.pth",
)
```

Resume uses a matching caller-built graph, optimizer parameter order/groups,
scheduler type/configuration, AMP and monitor policy. It restores completed epochs,
optimizer/scheduler/scaler and Python/NumPy/Torch RNG plus saved loader/sampler
generators. Retain the full run, including original args.yaml, CSV and best file.
A copied complete run may move directories because ownership is checked by run ID.
One incomplete trailing CSV publication can be repaired from the last checkpoint;
extra records beyond an explicitly selected checkpoint are removed on resume.
Selecting an older full checkpoint also resets last.pth to that selected state;
retain the corresponding best file, because a different historical best cannot
be reconstructed from the selected last weights. Mismatched best files fail clearly.
Epoch-level resume is supported; mid-epoch continuation and exact persistent-worker
RNG replay are not promised. CUDA RNG restoration requires compatible visible
CUDA devices. Hardware/worker/precision changes do not promise bitwise equivalence.

Checkpoint files are each atomically replaced using a same-directory temporary
file. This is not a multi-file filesystem transaction or power-loss durability
guarantee. Callback/write failures preserve the last published completed checkpoint;
logging resources close in finally. Partial epochs are not marked complete.
TensorBoard is optional; its absence does not disable CSV/train.log/native saves.
Completed-epoch time includes train/validation work, excluding checkpoint I/O.

## Report and graphics

The return value has exactly the existing six keys: source, config, best_epoch,
total_time_s, best_metrics and history. Both the return and a later
`reports.load(run, format="torch")` use the recorded monitor/mode by default;
explicit report-selection overrides remain available. Old Torch/detection logs
retain their existing AP-first auto behavior. Custom scalar keys survive parsing.

```python
from klygo import reports, graphics

grouped = reports.aggregate_runs({"classification": [report]}, metric_names=("accuracy",))
graphics.curves(grouped, metric="loss", split="train", show=False,
                save_path="artifacts/classification-loss.png")
```

Grouping is a mapping of strategy names to reports, not a bare report list.
See [aggregate_runs](../../reports/api/aggregate_runs.md) and
[curves](../../graphics/api/curves.md). No alternate report/graphics schema is added.

## Scope, errors and runnable example

Supported: ordinary single-optimizer native Torch tasks, optional validation,
custom scalar losses/metrics and epoch schedulers. Unsupported: distributed
training, multiple optimizers, GAN/specialized backward schedules, per-update
schedulers and automatic dataset/model discovery. Those use caller/native loops.

Invalid model/optimizer references, malformed callback results, missing monitor,
nonfinite loss, incompatible resume or reused output directories fail clearly.
The original exceptions from model/loss/evaluator/checkpoint I/O propagate.
See the [complete executable example](../../../examples/training/train.py),
[trainer tests](../../../test/training/test_torch.py), and [validation](../validation.md).


## Detection recipes

Use the active [Tiny YOLOv2 guide](../torch.md) or
[Faster R-CNN guide](../torchvision.md) for direct native COCO loading, explicit
step callbacks and separate metadata dictionaries. Runnable sources are
[Tiny YOLOv2](../../../examples/training/tiny_yolov2.py) and
[Faster R-CNN](../../../examples/training/faster_rcnn.py).
The older combined torch_detection recipe remains disabled.
