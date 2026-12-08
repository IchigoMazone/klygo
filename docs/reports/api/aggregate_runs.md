# `reports.aggregate_runs`

```python
reports.aggregate_runs(grouped_runs, *, format='yolo', best='auto', metric_names=('precision', 'recall', 'f1', 'mAP50', 'mAP50-95'), compare_pair=None)
```

Aggregate multi-seed training runs into summary tables and epoch curves.

```python
from klygo import reports

run_a = {"config": {"seed": 42}, "best_epoch": 5, "total_time_s": 100.0, "best_metrics": {"mAP50-95": 0.65}, "history": {"epoch": [1], "train/box_loss": [1.0]}}
run_b = {"config": {"seed": 100}, "best_epoch": 5, "total_time_s": 102.0, "best_metrics": {"mAP50-95": 0.67}, "history": {"epoch": [1], "train/box_loss": [0.9]}}
print(reports.aggregate_runs({"S1": [run_a, run_b]})["table"])
```

See [`examples/reports/aggregate_runs.py`](../../../examples/reports/aggregate_runs.py) and [`test/reports/test_reports.py`](../../../test/reports/test_reports.py).


Runs may be loaded report mappings, paths using the common `format`, or
`{"source": "run-dir", "format": "transformers"}` descriptors for mixed formats.
Epoch/step histories align by coordinate, not list position. Mixing epoch and
step axes within one group requires an explicit prior conversion.
Statistics use finite observations only. `n_valid` is reported per metric,
`history_n_valid` per point; missing observations never become zero.
Cross-format deltas require identical explicit `config.evaluation_protocol`;
provided dataset fingerprints must agree. Native AP from different recipes is
not automatically a fair comparison.
