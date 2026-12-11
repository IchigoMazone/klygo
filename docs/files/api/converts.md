# `files.converts`

```python
files.converts(data: 'str | bytes', source_format: 'str', target_format: 'str', *, source_options: 'Optional[Dict[str, Any]]' = None, target_options: 'Optional[Dict[str, Any]]' = None, **kwargs: 'Any') -> 'str | bytes'
```

Convert an in-memory payload from ``source_format`` to ``target_format``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.converts(...)`.

## Example

See [`converts.py`](../../../examples/files/converts.py) for an executable example.
