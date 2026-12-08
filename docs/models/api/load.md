# `models.load`

```python
models.load(model: Union[str, Any], *, device=None, dtype=None, device_map=None, **kwargs) -> klygo.models.base.BaseModel
```

Resolve and instantiate a Klygo model wrapper from metadata, a loaded `Config`, an exported model JSON file, a registry identifier, or an in-memory neural network module. Custom YOLO `.pt` paths use the Ultralytics fallback; other weight files and directories are not auto-detected.

## Contract

`models.load()` is the unified entry point for constructing model wrappers across all supported backends:

1. **Existing `BaseModel` instance**: Returned unchanged (`models.load(wrapper) is wrapper`).
2. **`klygo.config.Config` or `Mapping` / `box.Box` metadata**: Resolved via `models.configure()` and instantiated using the class declared under `"class"` (or `implementation=`).
3. **In-memory module with `.parameters()` (e.g., `torch.nn.Module`)**: Wrapped directly into a `READY` [`models.Detector`](Detector.md) instance with `backend="PyTorch (In-Memory)"`.
4. **Exported JSON file**: Loads files written by `models.export()` or `model.export()` when they contain the exported model schema.
5. **Built-in registry name (`models.json`)**: Uses lowercase `backend/model-name` identifiers, such as `"ultralytics/yolo11n"`, `"huggingface/locate-anything-3b"`, and `"torchvision/faster-rcnn-mobilenet-v3-large-fpn"`. The wrapper keeps its original upstream `model_id` (for example `yolo11n.pt` or `nvidia/LocateAnything-3B`). Old short names and provider aliases are no longer registry identifiers; pass custom checkpoint paths separately with `weights`.

Registered detectors expose an optional `model.weights` override. `model_id` continues to select the model architecture, config, and processor; `weights` selects the backend-native checkpoint source. Klygo passes compatibility checks to Ultralytics or Transformers.

`weights` (as well as prefixed `model_weights`) is supported as a priority parameter and resolves to `model.weights`. Persisting `model.weights` in the configuration keeps the selected checkpoint explicit and exportable.

```python
from klygo import config, models

cfg = config.load("config.json", verbose=False)
cfg = config.set(cfg, "model.weights", "weights/trained.pt")
detector = models.load(cfg)
```

For YOLO, `weights` is an Ultralytics checkpoint such as a `.pt` file. For Grounding DINO, it is a Hugging Face pretrained repository or directory loaded against the config from `model_id`. Locate Anything uses the config, tokenizer, and processor from `model_id`, then asks `AutoModel.from_pretrained()` to load `weights`; a local pretrained directory is the practical override when the two repositories do not share a revision.

Note: arbitrary JSON and `.yaml`, `.yml`, or `.toml` paths are not model exports. Load those configuration files first via `config.load(path)` or `Config(path).read()`.


## Load a native run directory

Keep the registry identifier to select the wrapper; pass a run directory as
`weights`. This also works with `model_weights`, a model group mapping, and
exported Klygo metadata. It does not infer the backend from a directory passed
as the first `model` argument.

```python
from klygo import models, reports

run = "artifacts/runs/rtmdet-demo"
detector = models.load("mmdet/rtmdet-tiny", weights=run, device="cuda:0")
report = reports.load(run, format="mmdet")
```

Resolution uses native best checkpoint names first, then `last_checkpoint`,
then recognized last/final names, then a single remaining checkpoint. Multiple
best candidates or multiple otherwise unranked checkpoints raise an error;
modification time is never used. RF-DETR prefers `checkpoint_best_total.pth`.
For an exact selection, pass the checkpoint file directly as before.

| Family | Directory contents |
|---|---|
| Torch / Torchvision | best/last `.pth` or `.pt`, with native checkpoint metadata |
| Ultralytics / YOLO-World | `weights/best.pt`, falling back to last; native checkpoint owns names/config |
| MMDetection | best/last `.pth` and a training `.py` config at run root |
| Detectron2 | best/final `.pth` or `.pkl`, training YAML, recorded names |
| PaddleDetection | best/final `.pdparams`, training YAML, recorded names |
| SuperGradients | `ckpt_best.pth` or `ckpt_latest.pth`, native processing metadata or sidecar |
| RF-DETR | `checkpoint_best_total.pth`, other best checkpoint or `checkpoint_last.pth` |
| Keras / KerasCV / KerasHub | full best/last `.keras`, or existing supported `.h5` weights with required architecture metadata |
| Hugging Face | existing pretrained directory, `export/`, or `checkpoint-N/` directories |
| TensorFlow OD | one exported directory containing `saved_model.pb`; raw training checkpoint needs native export first |

HF pretrained and Keras preset directories retain their native loading behavior.
In an HF run, an immediate `export/` or `exported/` takes precedence; otherwise
`best_model_checkpoint` from root trainer state (or the highest-step checkpoint's
state) is used. Without a recorded best, the highest numeric checkpoint step is
selected. Processor/tokenizer files required by the existing wrapper must also
be present; model shards alone do not make a complete pretrained export.

MMDetection, Detectron2 and Paddle config discovery prefers `training_config`
or `config`; otherwise exactly one matching root-level config is required.
Backend config inheritance and referenced datasets remain subject to the native
loader. Klygo does not flatten inherited configs or invent architecture settings.

Optional metadata can live in `klygo-checkpoint.json` at run root or in
`<checkpoint-file>.json` beside a selected file. Example:

```json
{
  "names": {"0": "cat", "1": "dog"},
  "model_config": "training_config.yaml"
}
```

Relative config paths in root metadata resolve against the run directory;
file-sidecar config paths resolve against that checkpoint's parent directory.
Selected-file metadata overrides root metadata; explicit `checkpoint_metadata`,
`class_names` and `model_config` arguments retain precedence. Explicit native
checkpoint metadata still follows the existing wrapper's precedence rules.
Names can also be recovered from `args.yaml` (`class_names`/`names`) or Paddle
`infer_cfg.yml`/`infer_cfg.yaml` (`label_list`). Missing names are not invented
from the number of outputs. A run must retain the names/config/processing needed
by its backend; a folder containing only anonymous weights is not sufficient.
The Keras training examples now save names beside their native checkpoints.

The resolver is read-only. No checkpoint, training log or source config is
rewritten. Resolved paths and recovered metadata are kept in the loaded wrapper's
metadata for export and benchmark reloads. Custom wrapper directory formats are
left to the custom wrapper.

## Parameters

- `model`: `str | os.PathLike[str] | Mapping[str, Any] | Config | BaseModel | Any` — model source, metadata mapping, or wrapper instance.
- `**kwargs`: `Any` — parameter overrides routed through `models.configure()`. Priority parameters use their unprefixed names (e.g., `threshold=0.4`); non-priority parameters use `<group>_<name>` (e.g., `post_iou=0.6`) or group mappings (`post={"threshold": 0.4}`).

## Returns

`klygo.models.base.BaseModel` — an initialized model wrapper (typically a [`Detector`](Detector.md) subclass) in `"READY"` state.

## Errors and edge cases

- Raises `FileNotFoundError` if a weights run directory has no supported checkpoint or required training config.
- Raises `ValueError` for ambiguous checkpoint/config selection inside a weights directory.

- Raises `TypeError` if `model` is a `.yaml`, `.yml`, or `.toml` path instead of a loaded `Config` or mapping.
- Raises `ValueError` if a JSON file does not contain the schema produced by `models.export()` or `model.export()`.
- Raises `ValueError` if `model` is a directory path.
- Raises `ValueError` if `model` is a local weight path instead of a registry name.
- Raises `ValueError` if `model` is an unknown registry identifier, if `"class"` metadata is missing/empty, or if `**kwargs` contains an undeclared parameter group.
- Raises `KeyError` if the target `"class"` import path does not exist or cannot be imported.

## Example

See [`load.py`](../../../examples/models/load.py) for a standalone executable script.

## Tests

See [`test_class_registry_backends.py`](../../../test/models/test_class_registry_backends.py) and [`test_metadata.py`](../../../test/models/test_metadata.py).

## Complete executable example

```python
"""Executable example for klygo.models.load."""

from klygo import models

# 1. Passing an existing wrapper returns it directly
existing = models.Detector()
assert models.load(existing) is existing

# 2. Loading from configured metadata with parameter overrides
flags = models.flags(model=False, post=True)
schema = models.metadata(
    flags,
    priority=models.priority(flags, post=("threshold",)),
    details=models.details(
        name="LocalDetector",
        task="Object-Detection",
        backend="PyTorch",
        library="custom",
    ),
)
configured = models.configure(
    "local-detector-v1",
    metadata=schema,
    implementation=models.Detector,
    threshold=0.35,
)

loaded = models.load(configured, threshold=0.6)
print(loaded.model_id, loaded.metadata.post.threshold)
```

Built-in KerasHub detection is available as `models.load("keras-hub/dfine-nano-coco")`.
See the [Keras execution guide](../execution/api/keras.md) for engine selection, native crop
geometry, thresholds, and the runnable D-FINE example.

## Runtime requests

`device`, `dtype` and `device_map` remain requested values in `metadata["model"]`;
wrappers do not cache private copies or rewrite them after native model changes.
`None` preserves native defaults. Only supported Hugging Face wrappers accept
`device_map`, and it cannot be combined with an explicit `device`.

Torch wrappers convert a dtype string at their native `.to()` call. APIs that
accept strings receive them unchanged. YOLO and SuperGradients apply placement
and dtype during initialization. YOLO leaves native predictor precision
defaults unchanged; forward calls do not repeat runtime arguments.
Explicit native prediction options keep their own behavior. RF-DETR creates
a native precision predictor and releases the construction model.
Wrappers do not whitelist dtype values; native conversion/loading errors propagate.
TensorFlow SavedModel has a fixed graph and its native loader does not accept
an explicit dtype; supplying one raises the native loader error.
