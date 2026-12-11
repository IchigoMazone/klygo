# `files.truncate`

```python
files.truncate(path: 'PathInput', size: 'int' = 0) -> 'Path'
```

Truncate a regular file to ``size`` bytes.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.truncate(...)`.

## Example

See [`truncate.py`](../../../examples/files/truncate.py) for an executable example.
