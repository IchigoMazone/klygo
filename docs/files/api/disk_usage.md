# `files.disk_usage`

```python
files.disk_usage(path: 'PathInput' = '.') -> 'dict[str, int]'
```

Return total, used, and free bytes for the filesystem containing ``path``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.disk_usage(...)`.

## Example

See [`disk_usage.py`](../../../examples/files/disk_usage.py) for an executable example.
