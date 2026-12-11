# `files.temp_file`

```python
files.temp_file(*, mode: 'str' = 'w+b', suffix: 'Optional[str]' = None, prefix: 'Optional[str]' = None, dir: 'Optional[PathInput]' = None, delete: 'bool' = True, encoding: 'Optional[str]' = None) -> 'Any'
```

Create and return a :class:`tempfile.NamedTemporaryFile` handle.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.temp_file(...)`.

## Example

See [`temp_file.py`](../../../examples/files/temp_file.py) for an executable example.
