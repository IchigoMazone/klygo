# `files.is_reserved`

```python
files.is_reserved(value: 'PathInput', *, platform: 'Optional[str]' = None) -> 'bool'
```

Return whether any component of ``value`` is a reserved device name.

## Contract

Part of the unified `klygo.files` public API.

## AI usage guidance

Prefer `from klygo import files` and call `files.is_reserved(...)`.

## Example

See [`is_reserved.py`](../../../examples/files/is_reserved.py) for an executable example.
