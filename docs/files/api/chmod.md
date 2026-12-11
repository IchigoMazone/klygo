# `files.chmod`

```python
files.chmod(path: 'PathInput', mode: 'int', *, follow_symlinks: 'bool' = True) -> 'Path'
```

Change file or directory permission bits.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.chmod(...)`.

## Example

See [`chmod.py`](../../../examples/files/chmod.py) for an executable example.
