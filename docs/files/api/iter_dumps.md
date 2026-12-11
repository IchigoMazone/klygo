# `files.iter_dumps`

```python
files.iter_dumps(data: 'Any', format: 'str' = 'jsonl', **kwargs: 'Any') -> 'Generator[str, None, None]'
```

Yield encoded chunks/records/documents lazily from an in-memory source.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.iter_dumps(...)`.

## Example

See [`iter_dumps.py`](../../../examples/files/iter_dumps.py) for an executable example.
