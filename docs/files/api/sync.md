# `files.sync`

```python
files.sync(source: 'PathInput', target: 'PathInput', *, delete: 'bool' = False, overwrite: 'bool' = True) -> 'dict[str, int]'
```

Synchronize files from ``source`` directory into ``target`` directory.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.sync(...)`.

## Example

See [`sync.py`](../../../examples/files/sync.py) for an executable example.
