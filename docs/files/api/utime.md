# `files.utime`

```python
files.utime(path: 'PathInput', times: 'Optional[tuple[float, float]]' = None, *, follow_symlinks: 'bool' = True) -> 'Path'
```

Set access and modification timestamps on ``path``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.utime(...)`.

## Example

See [`utime.py`](../../../examples/files/utime.py) for an executable example.
