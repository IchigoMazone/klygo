# `files.spooled_file`

```python
files.spooled_file(max_size: 'int' = 1048576, *, mode: 'str' = 'w+b', encoding: 'Optional[str]' = None) -> 'tempfile.SpooledTemporaryFile[Any]'
```

Return a :class:`tempfile.SpooledTemporaryFile` spilling to disk above ``max_size``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.spooled_file(...)`.

## Example

See [`spooled_file.py`](../../../examples/files/spooled_file.py) for an executable example.
