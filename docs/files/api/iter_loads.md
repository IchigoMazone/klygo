# `files.iter_loads`

```python
files.iter_loads(data: 'str | bytes', format: 'str' = 'jsonl', **kwargs: 'Any') -> 'Generator[Any, None, None]'
```

Stream decoded records/documents/lines from an in-memory payload.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.iter_loads(...)`.

## Example

See [`iter_loads.py`](../../../examples/files/iter_loads.py) for an executable example.
