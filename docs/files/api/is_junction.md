# `files.is_junction`

```python
files.is_junction(path: 'PathInput') -> 'bool'
```

Return whether ``path`` is a Windows directory junction.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.is_junction(...)`.

## Example

See [`is_junction.py`](../../../examples/files/is_junction.py) for an executable example.
