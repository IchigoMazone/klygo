# `files.replace`

```python
files.replace(source: 'PathInput', target: 'PathInput') -> 'Path'
```

Atomically replace ``target`` with ``source`` where supported by the OS.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.replace(...)`.

## Example

See [`replace.py`](../../../examples/files/replace.py) for an executable example.
