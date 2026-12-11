# `files.touch`

```python
files.touch(path: 'PathInput', mode: 'int' = 438, exist_ok: 'bool' = True) -> 'Path'
```

Create an empty file or update its modification timestamp.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.touch(...)`.

## Example

See [`touch.py`](../../../examples/files/touch.py) for an executable example.
