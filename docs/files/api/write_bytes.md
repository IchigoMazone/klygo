# `files.write_bytes`

```python
files.write_bytes(path: 'PathInput', data: 'Union[bytes, bytearray, memoryview]', *, overwrite: 'bool' = False) -> 'int'
```

Write binary ``data`` to ``path``, returning bytes written.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.write_bytes(...)`.

## Example

See [`write_bytes.py`](../../../examples/files/write_bytes.py) for an executable example.
