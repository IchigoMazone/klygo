# `files.temp_dir`

```python
files.temp_dir(*, suffix: 'Optional[str]' = None, prefix: 'Optional[str]' = None, dir: 'Optional[PathInput]' = None) -> 'tempfile.TemporaryDirectory[str]'
```

Create and return a :class:`tempfile.TemporaryDirectory` context manager.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.temp_dir(...)`.

## Example

See [`temp_dir.py`](../../../examples/files/temp_dir.py) for an executable example.
