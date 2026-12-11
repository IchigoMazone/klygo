# `files.is_mount`

```python
files.is_mount(path: 'PathInput') -> 'bool'
```

Return whether ``path`` is a filesystem mount point.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.is_mount(...)`.

## Example

See [`is_mount.py`](../../../examples/files/is_mount.py) for an executable example.
