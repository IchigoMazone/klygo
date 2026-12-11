# `files.append_bytes`

```python
files.append_bytes(path: 'PathInput', data: 'Union[bytes, bytearray, memoryview]') -> 'int'
```

Append binary ``data`` to ``path``, returning bytes written.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.append_bytes(...)`.

## Example

See [`append_bytes.py`](../../../examples/files/append_bytes.py) for an executable example.
