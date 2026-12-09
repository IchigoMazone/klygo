# `reports.load`

```python
reports.load(source, *, format='yolo', best='auto', mode='auto', verbose=False)
```

Load native training artifacts from a run directory or archive. Formats:
`yolo`, `mmdet`, `super_gradients`, `rfdetr`, `transformers`, `keras`,
`tensorflow`, `paddledet`, `detectron2`, and `torch`. KerasCV/KerasHub use
`keras`; Torchvision uses `torch`. Format selection is explicit.

The six public fields remain `source`, `config`, `best_epoch`, `total_time_s`,
`best_metrics`, and `history`. Missing metrics/time/epoch are `None`; history
columns align on their actual coordinates. Step-only logs have `best_epoch=None`,
with `config.axis="step"` and `config.best_step`. Keras CSVLogger and RF-DETR JSON
zero-based epochs become completed epochs (1-based); `native_epoch` and
`config.native_epoch_base` preserve the native coordinates.

`best="auto"` selects finite AP50:95, then AP50, then the last record with a
recorded fallback reason. `mode="min"` selects minimum loss; `mode="auto"`
minimizes loss and maximizes other metrics. `fitness` must exist in the logs;
no version-dependent fitness formula is invented. F1 requires both precision
and recall with the same known protocol. Native losses keep their own meaning.
Detectron2 bbox/AP is divided by 100; fractional native AP is unchanged.

| Format | Native artifact |
| --- | --- |
| yolo / torch | results.csv, args.yaml |
| mmdet | vis_data/scalars.json (JSONL) |
| detectron2 | metrics.json (JSONL) |
| rfdetr | log.txt / log.json (JSONL) or results.csv |
| transformers | trainer_state.json log_history |
| keras | history.csv / results.csv or TensorBoard |
| super_gradients / tensorflow | TensorBoard scalar/tensor events |
| paddledet | VisualDL vdlrecords or results.csv |

Install `klygo[training-reports]` for TensorBoard/reference COCO tools;
VisualDL needs its own compatible optional installation. Native version changes
may require new artifact mappings; an unreadable format raises an error.
Training and resume acceptance for every backend is tracked separately from log
parser fixture coverage.

```python
from tempfile import TemporaryDirectory
from klygo import files, reports

with TemporaryDirectory() as tmp:
    run = files.path(tmp) / "run"
    files.mkdir(run)
    files.save(run / "args.yaml", {"epochs": 2, "seed": 42}, overwrite=True, verbose=False)
    files.save(run / "results.csv", [{"epoch": 1, "metrics/mAP50-95(B)": 0.5, "time": 10.0}], overwrite=True, verbose=False)
    print(reports.load(run)["best_epoch"])
```

See [`examples/reports/load.py`](../../../examples/reports/load.py) and [`test/reports/test_reports.py`](../../../test/reports/test_reports.py).

## Generic Torch trainer selection

For runs written by `training.torch.train`, `format="torch", best="auto"` uses
the recorded monitor and mode rather than assuming an AP metric. Custom scalar
metrics remain in history/best_metrics. Explicit best/mode overrides still work;
legacy Torch logs keep AP-first auto selection. See [the trainer](../../training/api/train.md).
