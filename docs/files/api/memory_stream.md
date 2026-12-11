# `files.memory_stream`

```python
files.memory_stream(initial: 'Optional[Union[str, bytes]]' = None) -> 'Union[io.StringIO, io.BytesIO]'
```

Return an in-memory text or binary stream.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.memory_stream(...)`.

## Example

See [`memory_stream.py`](../../../examples/files/memory_stream.py) for an executable example.
