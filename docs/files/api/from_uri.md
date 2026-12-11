# `files.from_uri`

```python
files.from_uri(uri: 'str') -> 'Path'
```

Convert a ``file://`` URI into a local :class:`pathlib.Path`.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.from_uri(...)`.

## Example

See [`from_uri.py`](../../../examples/files/from_uri.py) for an executable example.
