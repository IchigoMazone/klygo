# `files.append`

```python
files.append(path: 'PathInput', data: 'Any', *, format: 'Optional[str]' = None, **kwargs: 'Any') -> 'None'
```

Append records, rows, YAML documents, or text lines to an existing or new file.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.append(...)`.

## Example

See [`append.py`](../../../examples/files/append.py) for an executable example.
