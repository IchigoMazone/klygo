# `files.stat`

```python
files.stat(path: 'PathInput', *, follow_symlinks: 'bool' = True) -> 'os.stat_result'
```

Return the native ``os.stat_result`` for ``path``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.stat(...)`.

## Example

See [`stat.py`](../../../examples/files/stat.py) for an executable example.
