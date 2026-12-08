# `klygo.reports`

Experiment log loading, multi-seed aggregation, and audit table builders.

## Public APIs

- [`load`](api/load.md)
- [`partition_summary`](api/partition_summary.md)
- [`aggregate_runs`](api/aggregate_runs.md)
- [`threshold_audit`](api/threshold_audit.md)
- [`mining_breakdown`](api/mining_breakdown.md)

Training log readers cover ten native artifact formats; see [load](api/load.md)
for files, scales, missing values and axis metadata. Native training examples
are kept outside the library in [examples/training](../../examples/training).
