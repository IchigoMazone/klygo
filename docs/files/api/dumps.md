# `files.dumps`

```python
files.dumps(data: 'Any', format: 'str' = 'json', **kwargs: 'Any') -> 'str | bytes'
```

Serialize an object to an in-memory string (or ``bytes`` for Pickle).

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.dumps(...)`.

## Example

See [`dumps.py`](../../../examples/files/dumps.py) for an executable example.
