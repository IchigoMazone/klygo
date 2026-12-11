# `files.loads`

```python
files.loads(data: 'str | bytes', format: 'str' = 'json', *, native: 'bool' = False, **kwargs: 'Any') -> 'Any'
```

Deserialize structured data from an in-memory string or bytes payload.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.loads(...)`.

## Example

See [`loads.py`](../../../examples/files/loads.py) for an executable example.
