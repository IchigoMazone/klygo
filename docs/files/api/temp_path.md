# `files.temp_path`

```python
files.temp_path(*, directory: 'bool' = False, suffix: 'Optional[str]' = None, prefix: 'Optional[str]' = None, dir: 'Optional[PathInput]' = None) -> 'Path'
```

Securely reserve a temporary file or directory path and return it.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.temp_path(...)`.

## Example

See [`temp_path.py`](../../../examples/files/temp_path.py) for an executable example.
