# `files.match`

```python
files.match(value: 'PathInput', pattern: 'str') -> 'bool'
```

Return whether ``value`` matches a glob ``pattern``.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.match(...)`.

## Example

See [`match.py`](../../../examples/files/match.py) for an executable example.
