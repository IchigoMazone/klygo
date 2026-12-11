# `files.mime_type`

```python
files.mime_type(path: 'PathInput') -> 'Optional[str]'
```

Estimate the MIME type of ``path`` from its filename.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.mime_type(...)`.

## Example

See [`mime_type.py`](../../../examples/files/mime_type.py) for an executable example.
